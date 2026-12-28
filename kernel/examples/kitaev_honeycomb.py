"""Kitaev model on a honeycomb lattice of 4 x 4 hexagons: every bond couples one spin component, and which one depends on its direction."""
import pathtube as pt

lattice = pt.HoneycombLattice(4, 4)
qubits = pt.Qubits(lattice)
bonds = dict(zip("xyz", lattice.bonds_by_direction))
paulis = {"x": qubits.pauli_x, "y": qubits.pauli_y, "z": qubits.pauli_z}


def correlation(component, first, second, couplings, duration, time_step=None):
    """The correlation on one bond, for the couplings (Kx, Ky, Kz), starting with all spins up."""
    hamiltonian = -sum(coupling * paulis[name][i] * paulis[name][j] for name, coupling in zip("xyz", couplings) for i, j in bonds[name])
    observable = paulis[component][first] * paulis[component][second]
    return pt.expectation(observable, qubits.all_zeros(), pt.time_evolution(hamiltonian, duration, time_step))


if __name__ == "__main__":
    in_the_middle = {name: next(bond for bond in bonds[name] if lattice.center in bond) for name in "xyz"}
    for time in (0.2, 0.4):
        values = {name: correlation(name, *bond, (1, 1, 1), time).compute(target_error=0.01) for name, bond in in_the_middle.items()}
        print(f"t = {time}:  " + "   ".join(f"{name} bond {result.value:+.3f} +- {result.estimated_error:.3f}" for name, result in values.items()),
              f"  sum {sum(result.value for result in values.values()):.3f}")
