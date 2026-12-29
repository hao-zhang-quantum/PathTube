# /// script
# dependencies = ["pathtube"]
# ///
"""Exact results for chaotic circuits are rare. The gates of a dual-unitary circuit remain unitary when space and time change places, and some of its
correlation functions can therefore be computed exactly. A signal that starts on one qubit travels along the edge of the light cone and is found nowhere
else. An experiment on 91 qubits used this to test a processor. This program computes the same signal on the same circuit, at and away from the solvable
point."""
import numpy as np
import pathtube as pt

QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1

X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])


def exponential(angle, product):
    """exp(-i angle P) for a product P of Pauli matrices."""
    return np.cos(angle) * np.eye(len(product)) - 1j * np.sin(angle) * product


def circuit(steps):
    field = np.kron(exponential(FIELD, Z), np.eye(2))
    ising = exponential(COUPLING, np.kron(Z, Z))
    kicks = np.kron(exponential(KICK, X), exponential(KICK, X))
    matrix = field @ ising @ kicks @ ising @ field

    gates = [pt.gates.hadamard(0)]
    for first in range(1, QUBITS - 1, 2):
        gates += [pt.gates.hadamard(first), pt.gates.controlled_not(first, first + 1)]
    for step in range(steps):
        gates += [pt.gates.unitary(matrix, first, first + 1)
                  for first in range(step % 2, QUBITS - 1, 2)]
    return pt.Circuit(gates)


def signal(qubit, steps):
    """The expectation value of X on this qubit."""
    qubits = pt.Qubits(QUBITS)
    return pt.expectation(qubits.pauli_x[qubit], qubits.all_zeros(), circuit(steps))


if __name__ == "__main__":
    print("steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside")
    for steps in (1, 3, 6, 9, 12):
        needed = signal(steps, steps).simulation_plan().active_qubits
        edge = signal(steps, steps).compute()
        inside = signal(steps - 1, steps).compute()
        formula = np.cos(2 * FIELD) ** steps
        print(f"{steps:<7} {needed:<20} {edge.value:+.6f}     {formula:+.6f}   {inside.value:+.6f}")
