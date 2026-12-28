"""Heisenberg model on a 6 x 6 lattice made of 2 x 2 plaquettes that are coupled weakly to each other. Few configurations are enough, so the path
tube follows the oscillations of the plaquettes to late times, where small windows cannot tell any more how accurate they are."""
import warnings

import pathtube as pt


def magnetization(row, column, weak, duration, time_step=None):
    lattice = pt.SquareLattice(6, 6)
    qubits = pt.Qubits(lattice)

    def strength(i, j):
        (row_1, column_1), (row_2, column_2) = lattice.position(i), lattice.position(j)
        return 1.0 if (row_1 // 2, column_1 // 2) == (row_2 // 2, column_2 // 2) else weak

    paulis = (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z)
    hamiltonian = sum(strength(i, j) * pauli[i] * pauli[j] for pauli in paulis for i, j in lattice.bonds) / 4
    return pt.expectation(qubits.pauli_z[row, column], qubits.neel_state(), pt.time_evolution(hamiltonian, duration, time_step))


if __name__ == "__main__":
    warnings.simplefilter("ignore")                   # the windows warn that they do not reach the target
    problem = magnetization(2, 2, weak=0.1, duration=4.0)
    print("small windows:", problem.compute(target_error=0.01, method="linked_clusters", largest_window=16))
    tube = problem.compute(target_error=0.01, method="path_tube")
    print("path tube:    ", tube)
    print("largest contributions at t = 2:", ", ".join(f"{contribution:+.3f}" for contribution in tube.path_tube(time=2.0).contributions[:6]))
