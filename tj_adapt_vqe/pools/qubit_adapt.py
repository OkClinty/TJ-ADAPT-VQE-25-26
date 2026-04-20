from itertools import combinations

from openfermion import QubitOperator
from qiskit.quantum_info.operators.linear_op import LinearOp  # type: ignore
from typing_extensions import Self, override

from ..utils.conversions import openfermion_to_qiskit
from ..utils.molecules import Molecule
from .pool import Pool


class QubitAdaptPool(Pool):
    """
    The Qubit-ADAPT pool: https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.2.020310.
    Equivalent to the Qubit excitation pool,
    except it extracts individual Pauli strings
    """

    def __init__(self: Self, molecule: Molecule, n_excitations: int = 2) -> None:
        super().__init__(molecule)

        self.n_qubits = molecule.data.n_qubits
        self.n_excitations = n_excitations

        self.operators, self.labels = self.make_operators_and_labels()

    @staticmethod
    @override
    def _name() -> str:
        """
        Returns the name of this class. Used in `Serializable`.
        """

        return "qubit_adapt_pool"

    @property
    @override
    def _config_params(self: Self) -> list[str]:
        """
        Returns the config attributes of this class. Used in `Serializable`.
        """

        return ["n_excitations"]

    def make_operators_and_labels(self: Self) -> tuple[list[LinearOp], list[str]]:
        """
        The method that generates the pool operators for the molecule as well as a label for each operator
        Should return a tuple of two equal length lists, where each element in the first list
        is the pool operator and each element in the second list is the label for that operator
        """
        operators = []
        labels = []

        ops = []
        labs = []
        for i in range(self.n_qubits):
            for j in range(self.n_qubits):
                if i != j:
                    ops.append(
                        openfermion_to_qiskit(
                            1j * QubitOperator(f"X{i}") * QubitOperator(f"Y{j}"),
                            self.n_qubits,
                        )
                    )
                    ops.append(
                        openfermion_to_qiskit(
                            1j * QubitOperator(f"Y{i}") * QubitOperator(f"X{j}"),
                            self.n_qubits,
                        )
                    )
                    labs.append("X" + str(i) + "Y" + str(j))
                    labs.append("Y" + str(i) + "X" + str(j))
        ops = [(op - op.conjugate().transpose()).simplify() for op in ops]
        operators += ops
        labels += labs

        ops = []
        labs = []
        for v1 in range(self.n_qubits):
            for v2 in range(self.n_qubits):
                for v3 in range(self.n_qubits):
                    for v4 in range(self.n_qubits):
                        if len(set([v1, v2, v3, v4])) == 4:
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"Y{v1}")
                                    * QubitOperator(f"X{v2}")
                                    * QubitOperator(f"X{v3}")
                                    * QubitOperator(f"X{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"X{v1}")
                                    * QubitOperator(f"Y{v2}")
                                    * QubitOperator(f"X{v3}")
                                    * QubitOperator(f"X{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"X{v1}")
                                    * QubitOperator(f"X{v2}")
                                    * QubitOperator(f"Y{v3}")
                                    * QubitOperator(f"X{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"X{v1}")
                                    * QubitOperator(f"X{v2}")
                                    * QubitOperator(f"X{v3}")
                                    * QubitOperator(f"Y{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"X{v1}")
                                    * QubitOperator(f"Y{v2}")
                                    * QubitOperator(f"Y{v3}")
                                    * QubitOperator(f"Y{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"Y{v1}")
                                    * QubitOperator(f"X{v2}")
                                    * QubitOperator(f"Y{v3}")
                                    * QubitOperator(f"Y{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"Y{v1}")
                                    * QubitOperator(f"Y{v2}")
                                    * QubitOperator(f"X{v3}")
                                    * QubitOperator(f"Y{v4}"),
                                    self.n_qubits,
                                )
                            )
                            ops.append(
                                openfermion_to_qiskit(
                                    1j
                                    * QubitOperator(f"Y{v1}")
                                    * QubitOperator(f"Y{v2}")
                                    * QubitOperator(f"Y{v3}")
                                    * QubitOperator(f"X{v4}"),
                                    self.n_qubits,
                                )
                            )
                            labs.append(
                                "Y"
                                + str(v1)
                                + "X"
                                + str(v2)
                                + "X"
                                + str(v3)
                                + "X"
                                + str(v4)
                            )
                            labs.append(
                                "X"
                                + str(v1)
                                + "Y"
                                + str(v2)
                                + "X"
                                + str(v3)
                                + "X"
                                + str(v4)
                            )
                            labs.append(
                                "X"
                                + str(v1)
                                + "X"
                                + str(v2)
                                + "Y"
                                + str(v3)
                                + "X"
                                + str(v4)
                            )
                            labs.append(
                                "X"
                                + str(v1)
                                + "X"
                                + str(v2)
                                + "X"
                                + str(v3)
                                + "Y"
                                + str(v4)
                            )
                            labs.append(
                                "X"
                                + str(v1)
                                + "Y"
                                + str(v2)
                                + "Y"
                                + str(v3)
                                + "Y"
                                + str(v4)
                            )
                            labs.append(
                                "Y"
                                + str(v1)
                                + "X"
                                + str(v2)
                                + "Y"
                                + str(v3)
                                + "Y"
                                + str(v4)
                            )
                            labs.append(
                                "Y"
                                + str(v1)
                                + "Y"
                                + str(v2)
                                + "X"
                                + str(v3)
                                + "Y"
                                + str(v4)
                            )
                            labs.append(
                                "Y"
                                + str(v1)
                                + "Y"
                                + str(v2)
                                + "Y"
                                + str(v3)
                                + "X"
                                + str(v4)
                            )
        ops = [(op - op.conjugate().transpose()).simplify() for op in ops]
        operators += ops
        labels += labs

        rem = set()
        for j, op in enumerate(operators):
            if all(j == 0 for j in op.coeffs):
                rem.add(j)
        operators = [k for j, k in enumerate(operators) if j not in rem]
        labels = [k for j, k in enumerate(labels) if j not in rem]

        return operators, labels

    @override
    def get_op(self: Self, idx: int) -> LinearOp:
        return self.operators[idx]

    @override
    def get_label(self: Self, idx: int) -> str:
        return self.labels[idx]

    @override
    def __len__(self: Self) -> int:
        return len(self.operators)
