"""Two flipped spins in an 8 x 8 ferromagnet. They spread as waves, unless a strong attraction binds them into a pair."""
import pathtube as pt


def flipped(row, column, attraction, duration, time_step=None):
    """The probability that this spin is flipped."""
    lattice = pt.SquareLattice(8, 8)
    qubits = pt.Qubits(lattice)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = -sum(x[i] * x[j] + y[i] * y[j] + attraction * z[i] * z[j] for i, j in lattice.bonds) / 4
    start = [1 if site in (lattice.site(3, 3), lattice.site(3, 4)) else 0 for site in range(64)]
    evolution = pt.time_evolution(hamiltonian, duration, time_step)
    return pt.expectation((1 - z[row, column]) / 2, qubits.computational_basis_state(start), evolution)


if __name__ == "__main__":
    for attraction in (0.0, 1.0, 5.0):
        result = flipped(3, 3, attraction, duration=4.0).compute(target_error=0.001)
        print(f"attraction {attraction}: probability {result.value:.4f} that the first spin is still flipped at t = 4   "
              f"({result.elapsed_seconds:.1f} s)")
