# /// script
# dependencies = ["pathtube"]
# ///
"""The terms of a Hamiltonian do not commute, and a quantum computer cannot apply them at the same time. A Trotter formula applies them one after the
other in many short steps, and the result differs from the true evolution by an error that shrinks with the step. This program measures the error of the
first-order and of the second-order formula for a chain of spins."""
import numpy as np
import pathtube as pt

SPINS, COUPLING, FIELD, TIME = 10, 1.0, 0.7, 2.0
MIDDLE = SPINS // 2

qubits = pt.Qubits(SPINS)
bonds = [(i, i + 1) for i in range(SPINS - 1)]


def trotter(steps, order):
    """<Y> in the middle after a circuit of so many steps."""
    step = TIME / steps
    couplings = [pt.gates.rotation_zz(i, j, -2 * COUPLING * step) for i, j in bonds]
    fields = [pt.gates.rotation_x(i, -2 * FIELD * step) for i in range(SPINS)]
    half_fields = [pt.gates.rotation_x(i, -FIELD * step) for i in range(SPINS)]
    one_step = couplings + fields if order == 1 else half_fields + couplings + half_fields
    circuit = pt.Circuit(steps * one_step)
    return pt.expectation(qubits.pauli_y[MIDDLE], qubits.all_zeros(), circuit).compute().value


def exact():
    """The evolution without steps, from the matrix of the Hamiltonian."""
    def product(*factors):                       # of (Pauli matrix, spin)
        matrices = [np.eye(2)] * SPINS
        for matrix, spin in factors:
            matrices[spin] = matrix
        result = np.eye(1)
        for matrix in matrices:
            result = np.kron(result, matrix)
        return result

    x, y, z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    matrix = -COUPLING * sum(product((z, i), (z, j)) for i, j in bonds)
    matrix = matrix - FIELD * sum(product((x, i)) for i in range(SPINS))
    energies, vectors = np.linalg.eigh(matrix)
    state = vectors @ (np.exp(-1j * energies * TIME) * vectors[0])
    return (state.conj() @ product((y, MIDDLE)) @ state).real


if __name__ == "__main__":
    without_steps = exact()
    print(f"without steps: {without_steps:+.6f}")
    print("steps   first order   error        second order   error")
    for steps in (4, 8, 16, 32, 64):
        first, second = trotter(steps, 1), trotter(steps, 2)
        print(f"{steps:<7} {first:+.6f}     {first - without_steps:+.6f}    "
              f"{second:+.6f}      {second - without_steps:+.6f}")
