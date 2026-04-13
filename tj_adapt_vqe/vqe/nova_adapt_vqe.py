import json
from enum import Enum

import numpy as np
import scipy.linalg as la
from qiskit.circuit import Gate, QuantumCircuit  # type: ignore
from qiskit.quantum_info.operators.linear_op import LinearOp  # type: ignore
from scipy.sparse.linalg import svds
from tqdm import tqdm  # type: ignore
from typing_extensions import Self, override

from ..ansatz import Ansatz
from ..observables import Observable, SparsePauliObservable
from ..observables.measure import Measure
from ..observables.qiskit_backend import QiskitBackend
from ..optimizers import Optimizer
from ..pools import Pool
from ..utils.conversions import prepend_params
from ..utils.molecules import Molecule
from .adapt_vqe import ADAPTVQE, ADAPTConvergenceCriteria
from .vqe import VQE


class NoVaADAPT(ADAPTVQE):
    def __init__(
        self,
        *args,
        gamma_strategy="constant",
        gamma_constant=1.0,
        switch_to_vqe_iter=-1,
        **kwargs,
    ):
        self.gamma_strategy = gamma_strategy
        self.gamma_constant = gamma_constant
        self.switch_to_vqe_iter = switch_to_vqe_iter

        super().__init__(*args, **kwargs)

        self.logger.add_config_option("gamma_strategy", gamma_strategy)
        self.logger.add_config_option("gamma_constant", gamma_constant)
        self.logger.add_config_option("switch_to_vqe_iter", switch_to_vqe_iter)

    def _run_information(self) -> str:
        return f"NoVa-ADAPT-{self.gamma_strategy} {super()._run_information()}"

    def _get_spectral_norm(self, op) -> float:
        mat = op.to_matrix(sparse=True)
        try:
            return float(svds(mat, k=1, return_singular_vectors=False)[0])
        except:
            return float(la.norm(mat.toarray(), ord=2))

    def _eval_energy(self, param_val: float, new_indices: list[int]) -> float:
        params = self.param_vals.copy()
        for idx in new_indices:
            params[idx] = param_val

        m = Measure(
            self.transpiled_circuit,
            params,
            [self.hamiltonian],
            qiskit_backend=self.qiskit_backend,
        )
        return float(m.evs[self.hamiltonian])

    def eta(self, max_idx: int, new_indices: list[int]) -> float:
        if len(new_indices) == 0:
            return 0.0

        epsilon = 1e-4
        e_0 = self._eval_energy(-epsilon, new_indices)
        e_1 = self._eval_energy(0, new_indices)
        e_2 = self._eval_energy(epsilon, new_indices)

        d1 = (e_2 - e_0) / (2 * epsilon)
        d2 = (e_2 - 2 * e_1 + e_0) / (epsilon**2)

        if self.gamma_strategy == "constant":
            return -self.gamma_constant * d1
        elif self.gamma_strategy == "second_derivative":
            return -d1 / d2 if d2 > 1e-8 else -self.gamma_constant * d1
        elif self.gamma_strategy == "lower_bound":
            mh = self._get_spectral_norm(self.hamiltonian.operator)
            ops = self.pool.get_op(max_idx)
            op_mat = sum(ops) if isinstance(ops, list) else ops
            ma = self._get_spectral_norm(op_mat)
            return -d1 / (4 * mh * ma * ma)

        raise ValueError(f"bro really: {self.gamma_strategy}")

    def _log_circuit_metrics(self) -> None:
        self.logger.add_logged_value("n_params", len(self.param_vals), t=self.vqe_it)
        self.logger.add_logged_value(
            "circuit_depth", self.circuit.depth(), t=self.vqe_it
        )
        op_counts = self.transpiled_circuit.count_ops()
        self.logger.add_logged_value(
            "cnot_count", op_counts["cx"] if "cx" in op_counts else 0, t=self.vqe_it
        )

    def run(self, show_pbar: bool = True) -> None:
        created_pbar = False
        if self.progress_bar is None:
            self.progress_bar = tqdm(disable=not show_pbar)
            self.progress_bar.set_description_str(self._make_progress_description())
            created_pbar = True

        self._log_circuit_metrics()
        self._vqe_iteration_hook(
            self.param_vals if len(self.param_vals) > 0 else np.array([])
        )

        while self.max_adapt_iter == -1 or self.adapt_vqe_it < self.max_adapt_iter:
            max_grad, max_idx = self._find_best_operator()

            self.logger.add_logged_value("adapt_operator_idx", max_idx)
            self.logger.add_logged_value("adapt_operator_grad", max_grad)
            self.logger.add_logged_value(
                "adapt_operator_label", self.pool.get_label(max_idx), file=True
            )

            if self._is_converged():
                break

            old_params = {
                p.name: val
                for p, val in zip(self.transpiled_circuit.parameters, self.param_vals)
            }

            new_op = self._prepare_new_op(max_idx)
            self.circuit.compose(new_op, inplace=True)
            self.transpiled_circuit = self._transpile_circuit(self.circuit)

            new_param_vals = np.zeros(len(self.transpiled_circuit.parameters))
            new_indices = []

            for i, p in enumerate(self.transpiled_circuit.parameters):
                if p.name in old_params:
                    new_param_vals[i] = old_params[p.name]
                else:
                    new_indices.append(i)

            self.param_vals = new_param_vals

            if 0 <= self.switch_to_vqe_iter <= self.adapt_vqe_it:
                VQE.run(self, show_pbar=False)
                self.optimizer.reset()
            else:
                eta_val = self.eta(max_idx, new_indices)
                for idx in new_indices:
                    self.param_vals[idx] = eta_val

                self._log_circuit_metrics()
                self._vqe_iteration_hook(self.param_vals)

            energy = self.logger.logged_values["energy"][-1]
            self.logger.add_logged_value("adapt_energy", energy)
            if self.molecule.data.fci_energy is not None:
                self.logger.add_logged_value(
                    "adapt_energy_percent", abs(energy - self.molecule.data.fci_energy)
                )

            self.adapt_vqe_it += 1

        if created_pbar:
            self.logger.end()
            self.progress_bar.close()
