"""A quantum echo on 36 qubits, calculated with a few of its worldlines.

Every two-qubit gate swaps two qubits and adds a phase. The quantum states move through the lattice, each along its worldline, and only the
phases couple them. A complete state vector would take a terabyte of memory. The averaging engine keeps a few worldlines as quantum states and
puts random signs in place of the others."""
import numpy as np

import pathtube as pt

SIDE = 6


def random_circuit(layers, seed=1):
    """Random quarter turns of all qubits, then two-qubit gates on a quarter of the bonds, in turn."""
    generator, gates = np.random.default_rng(seed), []
    for layer in range(layers):
        gates += [pt.gates.rotation("XYZ"[generator.integers(3)], qubit, np.pi / 2) for qubit in range(SIDE ** 2)]
        step, start = (1 if layer % 2 == 0 else SIDE), layer // 2 % 2
        for site in range(SIDE ** 2):
            position = site % SIDE if step == 1 else site // SIDE
            if position % 2 == start and position + 1 < SIDE:
                gates.append(pt.gates.fermionic_simulation(site, site + step, swap_angle=np.pi / 2, phase_angle=0.36))
    return pt.Circuit(gates)


def correlator(layers=10, butterfly=(1, 2), measured=(3, 3)):
    """How much a flip of one qubit in the middle of the echo disturbs another one: 1 if not at all."""
    qubits = pt.Qubits(pt.SquareLattice(SIDE, SIDE))
    return pt.otoc(random_circuit(layers), butterfly_operator=qubits.pauli_x[butterfly], measured_operator=qubits.pauli_z[measured],
                   initial_state=qubits.all_zeros())


if __name__ == "__main__":
    problem = correlator()
    worldlines = problem.worldlines()
    path = worldlines.paths[worldlines.order[0]]
    print(f"{len(worldlines)} worldlines matter; the measured one runs through the qubits", *[qubit for _, qubit in path][:11])
    for number in (4, 6, 8, 10, 12):
        print(problem.compute(kept_worldlines=number))
