"""Heisenberg model between the square and the triangular lattice: a Neel state melts faster when a bond along one diagonal frustrates it."""
import pathtube as pt


def magnetization(row, column, diagonal, duration, time_step=None):
    lattice = pt.SquareLattice(6, 6)
    qubits = pt.Qubits(lattice)
    diagonals = [(lattice.site(r, c), lattice.site(r + 1, c + 1)) for r in range(5) for c in range(5)]

    def exchange(bonds):                              # S_i . S_j, summed over the bonds
        return sum(pauli[i] * pauli[j] for pauli in (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z) for i, j in bonds) / 4

    hamiltonian = exchange(lattice.bonds) + diagonal * exchange(diagonals)
    return pt.expectation(qubits.pauli_z[row, column], qubits.neel_state(), pt.time_evolution(hamiltonian, duration, time_step))


if __name__ == "__main__":
    for diagonal, name in ((0.0, "square lattice"), (1.0, "triangular lattice")):
        for time in (0.5, 1.0):
            print(f"{name:18s} t = {time}:", magnetization(2, 2, diagonal, time).compute(target_error=0.01))
