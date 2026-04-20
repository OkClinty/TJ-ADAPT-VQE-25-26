import numpy as np
import scipy.linalg as la
from scipy.sparse.linalg import svds
from tqdm import tqdm  # type: ignore
from typing_extensions import override

from ..observables.measure import Measure
from .nova_adapt_vqe import NoVaADAPT
from .vqe import VQE


class RandomADAPT(NoVaADAPT):

    @override
    def _run_information(self) -> str:
        return f"{self.pool._name()} Random-ADAPT {super()._run_information().replace(self.pool._name(), "").strip()}"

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
