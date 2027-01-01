"""Exchange of 0 and 1 on some of the qubits.

A model can conserve the number of particles although it does not conserve the number of ones: with a particle written as 1 on some sites and
as 0 on others, or for spins after a rotation of every second one. If the names of the two states are exchanged on the right qubits, the
number of ones is conserved, and exact calculations need far fewer configurations. The values stay the same.
"""
from dataclasses import replace

import numpy as np

from .evolution import Evolution
from .gate_table import matrix_conserves_ones
from .operators import Operator, ProductState
from .state_vector import definite_ones


def flipped_matrix(matrix, flips):
    """The matrix of a gate after the exchange. `flips` says for each of its qubits, the first being the most significant, whether it is flipped."""
    mask = sum(1 << place for place, flip in enumerate(reversed(flips)) if flip)
    order = np.arange(len(matrix)) ^ mask
    return matrix[np.ix_(order, order)]


def flipped_operator(operator, qubits):
    """Y and Z change their sign on the flipped qubits."""
    return Operator({string: coefficient * (-1) ** sum(qubit in qubits and letter != "X" for qubit, letter in string)
                     for string, coefficient in operator.terms.items()}) if qubits else operator


def flipped_state(state, qubits):
    return ProductState([amplitudes[::-1] if qubit in qubits else amplitudes for qubit, amplitudes in enumerate(state.single_qubit_states)],
                        state.lattice) if qubits else state


def flipped_evolution(evolution, qubits):
    """Gates that shared a matrix still do if the same of their qubits are flipped."""
    if not qubits:
        return evolution
    known, gates = {}, []
    for gate in evolution.gates:
        flips = tuple([qubit in qubits for qubit in gate.qubits])
        if any(flips):
            key = id(gate.matrix), id(gate.generator), flips
            if key not in known:
                generator = gate.generator and replace(gate.generator, hamiltonian=flipped_matrix(gate.generator.hamiltonian, flips))
                known[key] = {"matrix": flipped_matrix(gate.matrix, flips), "generator": generator}
            gate = gate.changed(**known[key])
        gates.append(gate)
    splitting = evolution.splitting and replace(evolution.splitting,
                                                rescaled=lambda factor: flipped_evolution(evolution.with_time_steps(factor), qubits))
    return Evolution(gates, evolution.duration, splitting)


def flips_that_conserve_ones(initial_state, gates):
    """The qubits on which 0 and 1 have to be exchanged so that every gate conserves the number of ones. None are given if it is conserved
    already, if there are no such qubits, or if the initial state does not have a definite number."""
    if definite_ones(initial_state.single_qubit_states) < 0:
        return frozenset()
    kinds, partners = {}, {}                    # partners[qubit] = {partner: whether exactly one of the two has to be flipped}
    for (qubits, _), matrix in {(gate.qubits, id(gate.matrix)): gate.matrix for gate in gates}.items():
        if id(matrix) not in kinds:
            kinds[id(matrix)] = matrix_conserves_ones(matrix), len(matrix) == 4 and matrix_conserves_ones(flipped_matrix(matrix, (True, False)))
        as_it_is, after_a_flip = kinds[id(matrix)]
        if not as_it_is and not after_a_flip:
            return frozenset()
        if as_it_is != after_a_flip and len(matrix) == 4:
            first, second = qubits
            for qubit, partner in ((first, second), (second, first)):
                if partners.setdefault(qubit, {}).setdefault(partner, after_a_flip) != after_a_flip:
                    return frozenset()
    if all(as_it_is for as_it_is, _ in kinds.values()):
        return frozenset()
    ones, flipped, found = [abs(state[1]) > 0.5 for state in initial_state.single_qubit_states], {}, set()
    for start in sorted(partners):
        if start in flipped:
            continue
        flipped[start], connected = False, [start]
        for qubit in connected:
            for partner, differs in partners[qubit].items():
                if partner not in flipped:
                    flipped[partner] = flipped[qubit] != differs
                    connected.append(partner)
                elif flipped[partner] != (flipped[qubit] != differs):
                    return frozenset()
        # Either these qubits or the other ones that are connected to them can be flipped. The fewer ones, the fewer configurations.
        number = sum(ones[qubit] != flipped[qubit] for qubit in connected)
        others = 2 * number > len(connected)
        found.update(qubit for qubit in connected if flipped[qubit] != others)
    return frozenset(found)
