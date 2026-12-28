"""How much every term of a Hamiltonian matters: the change of a measured value with the strength of single bonds and fields on a 7 x 7 lattice."""
import pathtube as pt

lattice = pt.SquareLattice(7, 7)
qubits = pt.Qubits(lattice)
x, z = qubits.pauli_x, qubits.pauli_z


def magnetization(duration):
    """Of the spin in the middle, after a quench of the transverse-field Ising model."""
    hamiltonian = -sum(z[i] * z[j] for i, j in lattice.bonds) - 2 * sum(x)
    return pt.expectation(z[3, 3], qubits.all_zeros(), pt.time_evolution(hamiltonian, duration))


if __name__ == "__main__":
    result = magnetization(duration=0.4).compute(target_error=0.01)
    print("magnetization in the middle:", result)
    for name, term in (("the field on the middle spin", -x[3, 3]), ("the field on a neighbour", -x[3, 4]), ("the field two sites away", -x[3, 5]),
                       ("the bond to a neighbour", -z[3, 3] * z[3, 4]), ("the next bond", -z[3, 4] * z[3, 5])):
        derivative = result.derivative(with_respect_to=term)
        print(f"change with {name:30s} {derivative.value:+.4f} +- {derivative.estimated_error:.4f}")
