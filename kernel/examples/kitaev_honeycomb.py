"""Kitaev model on a honeycomb lattice of 36 sites: every bond couples one spin component, and which one depends on its direction.

The honeycomb lattice is drawn as a brick wall: a square lattice on which every second vertical bond is missing.
"""
import pathtube as pt

lattice = pt.SquareLattice(6, 6)
qubits = pt.Qubits(lattice)
sites = [(row, column) for row in range(6) for column in range(6)]
bonds = {
    "x": [((r, c), (r, c + 1)) for r, c in sites if c < 5 and (r + c) % 2 == 0],
    "y": [((r, c), (r, c + 1)) for r, c in sites if c < 5 and (r + c) % 2 == 1],
    "z": [((r, c), (r + 1, c)) for r, c in sites if r < 5 and (r + c) % 2 == 0],
}
paulis = {"x": qubits.pauli_x, "y": qubits.pauli_y, "z": qubits.pauli_z}


def correlation(component, first, second, couplings, duration, time_step=None):
    """The correlation on one bond, for the couplings (Kx, Ky, Kz), starting with all spins up."""
    hamiltonian = -sum(coupling * paulis[name][i] * paulis[name][j] for name, coupling in zip("xyz", couplings) for i, j in bonds[name])
    observable = paulis[component][first] * paulis[component][second]
    return pt.expectation(observable, qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, time_step))


if __name__ == "__main__":
    in_the_middle = {"x": ((2, 2), (2, 3)), "y": ((2, 1), (2, 2)), "z": ((2, 2), (3, 2))}
    for time in (0.2, 0.4):
        values = {name: correlation(name, *bond, (1, 1, 1), time).compute(target_error=0.01) for name, bond in in_the_middle.items()}
        print(f"t = {time}:  " + "   ".join(f"{name} bond {result.value:+.3f} +- {result.estimated_error:.3f}" for name, result in values.items()),
              f"  sum {sum(result.value for result in values.values()):.3f}")
