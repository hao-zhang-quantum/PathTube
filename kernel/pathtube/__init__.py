"""PathTube: expectation values of quantum dynamics.

    import pathtube as pt

    qubits      = pt.Qubits(12)
    hamiltonian = -sum(qubits.pauli_z[i] * qubits.pauli_z[i + 1] for i in range(11)) - 1.05 * sum(qubits.pauli_x)
    evolution   = pt.time_evolution(hamiltonian, duration=1.0)
    result      = pt.expectation(qubits.pauli_z[6], qubits.all_zeros(), evolution).compute(target_error=0.01)
    result.value, result.estimated_error
"""
try:
    from . import _compiled_kernel, _state_vector
except ImportError as error:
    raise ImportError("the C++ kernels of PathTube are not built for this Python; install the package with `pip install .` in its folder, "
                      f"or with `pip install -e .` if you want to change it ({error})") from error
from . import gates
from .evolution import Circuit, Evolution, Gate, time_evolution
from .expectation import ExpectationValue, expectation, otoc
from .lattice import Chain, HeavyHexLattice, HoneycombLattice, KagomeLattice, Lattice, SquareLattice, TriangularLattice
from .operators import Operator, ProductState, Qubits
from .result import PathTube, Result
from .saving import load_problem

__version__ = "0.1.4"
__all__ = ["Chain", "Circuit", "Evolution", "ExpectationValue", "Gate", "HeavyHexLattice", "HoneycombLattice", "KagomeLattice", "Lattice",
           "Operator", "PathTube", "ProductState", "Qubits", "Result", "SquareLattice", "TriangularLattice", "expectation", "gates",
           "load_problem", "otoc", "time_evolution"]
