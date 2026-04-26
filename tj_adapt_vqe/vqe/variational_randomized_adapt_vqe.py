import numpy as np
from tqdm import tqdm  # type: ignore
from typing_extensions import override

from ..observables.measure import Measure
from .nova_adapt_vqe import NoVaADAPT
from .vqe import VQE


class VariationalRandomADAPT(NoVaADAPT):

    @override
    def _run_information(self) -> str:
        return f"{self.pool._name()} Variational-Random-ADAPT {super()._run_information().replace(self.pool._name(), "").strip()}"

    @override
    def _find_best_operator(self) -> tuple[float, int]:
        if len(self.pool) == 1:
            return 1.0, 0

        ITER = len(self.pool) * 3
        for iter in range(ITER):
            idx = np.random.randint(len(self.pool))
            start = sum(self.commutator_op_counts[:idx])  # type: ignore
            count = self.commutator_op_counts[idx]  # type: ignore
            coms = self.commutators[start : start + count]  # type: ignore

            m = Measure(
                self.transpiled_circuit,
                self.param_vals,
                coms,
                qiskit_backend=self.qiskit_backend,
            )

            grad = sum(abs(m.evs[x]) for x in coms)

            if grad > self.conv_threshold:
                return grad, idx

            if iter == ITER - 1:
                return grad, idx
        return 0.404, 404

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

            VQE.run(self, show_pbar=False)
            self.optimizer.reset()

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
