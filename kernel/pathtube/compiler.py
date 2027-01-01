"""Simplification of an evolution before it is simulated. The observable is known in advance, so everything that cannot reach it is removed:

1. a gate that meets its own inverse disappears with it (the outer parts of an echo cancel in this way);
2. gates outside the causal cone of the observable are dropped;
3. the remaining gates are collected into steps, each acting on one or two small groups of qubits.
"""
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import groupby

import numpy as np

from .operators import PAULI_MATRICES

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
EXCHANGED = np.ix_([0, 2, 1, 3], [0, 2, 1, 3])       # a matrix on two qubits, with the qubits in the other order


@dataclass
class Step:
    """Gates that are applied together. `groups` are the one or two groups of qubits they act on, `time` is when the last of them ends."""
    groups: tuple
    gates: list = field(default_factory=list)
    time: float = 0.0


def cancel_inverse_pairs(gates, only_adjoints=False):
    """`only_adjoints` leaves alone what is inverse by chance, such as two equal CNOT gates that were not made with adjoint()."""
    kept, last_on_qubit, known = {}, {}, {}

    def cancel(first, second):
        """Most gates of an evolution share their matrices, so few pairs are different."""
        key = id(first.matrix), id(first.generator), id(second.matrix), id(second.generator), first.qubits == second.qubits
        if key not in known:
            known[key] = are_inverse(first, second)
        return known[key]

    for index, gate in enumerate(gates):
        previous = {last_on_qubit[qubit][-1] if last_on_qubit.get(qubit) else None for qubit in gate.qubits}
        partner = previous.pop() if len(previous) == 1 else None
        if partner is not None and set(kept[partner].qubits) == set(gate.qubits) and cancel(kept[partner], gate) and (
                not only_adjoints or kept[partner].origin == -gate.origin):
            del kept[partner]
            for qubit in gate.qubits:
                last_on_qubit[qubit].pop()
        else:
            kept[index] = gate
            for qubit in gate.qubits:
                last_on_qubit.setdefault(qubit, []).append(index)
    return list(kept.values())


def are_inverse(first, second):
    if (first.generator is None) != (second.generator is None):
        return False             # only one of the two depends on the Hamiltonian, so the pair matters for derivatives
    in_order = (lambda matrix: matrix) if first.qubits == second.qubits else (lambda matrix: SWAP @ matrix @ SWAP)
    if first.generator is not None:
        # exp(-i t H) and exp(-i t (-H)) are inverse as well, but a term added to both Hamiltonians would not cancel
        size, duration = np.abs(second.generator.hamiltonian).max(), abs(second.generator.duration)
        if np.abs(in_order(first.generator.hamiltonian) - second.generator.hamiltonian).max() > 1e-12 * size or (
                abs(first.generator.duration + second.generator.duration) > 1e-12 * duration):
            return False
    matrix = in_order(first.matrix)
    return np.abs(second.matrix @ matrix - np.eye(len(matrix))).max() < 1e-12


def is_diagonal(matrix):
    return not np.count_nonzero(matrix - np.diag(np.diag(matrix)))


@lru_cache
def single_paulis(number):
    """The Pauli matrices on each of so many qubits, as an array with the indices (qubit, X Y Z, row, column)."""
    return np.array([[np.kron(np.kron(np.eye(2 ** place), PAULI_MATRICES[letter]), np.eye(2 ** (number - place - 1))) for letter in "XYZ"]
                     for place in range(number)])


def conserved_axes(matrix):
    """For every qubit of a gate or a Hamiltonian, the Pauli matrices on it that commute with it: Z on both qubits of a ZZ rotation, Z on the
    control and X on the target of a CNOT, and all three where it does nothing."""
    paulis = single_paulis(len(matrix).bit_length() - 1)
    differences = np.abs(matrix @ paulis - paulis @ matrix).max(axis=(2, 3))
    return [{letter for letter, difference in zip("XYZ", row) if difference < 1e-12} for row in differences.tolist()]


def keep_causal_cone(gates, observable, perturbed=()):
    """The gates that can influence the observable. Carried back in time to a gate, the observable contains certain Pauli matrices on every qubit.
    If the gate commutes with all of them, it does not matter: a ZZ rotation where there is nothing but Z, an XX rotation where there is nothing
    but X. `perturbed` are the qubits (in ascending order) on which an operator that does not commute in this way is going to be added to the
    Hamiltonian; their gates count as if they commuted with nothing."""
    axes, contained, kept = {}, {}, []
    for string in observable.terms:
        for qubit, letter in string:
            contained.setdefault(qubit, set()).add(letter)
    for gate in reversed(gates):
        if contained.keys().isdisjoint(gate.qubits):
            continue
        if id(gate.matrix) not in axes:
            axes[id(gate.matrix)] = conserved_axes(gate.matrix)
        conserved = [set()] * len(gate.qubits) if tuple(sorted(gate.qubits)) in perturbed else axes[id(gate.matrix)]
        if all(contained.get(qubit, set()) <= letters for qubit, letters in zip(gate.qubits, conserved)):
            continue
        for qubit, letters in zip(gate.qubits, conserved):
            if len(letters) < 3:
                contained[qubit] = contained.get(qubit, set()) | (letters or {"X", "Y", "Z"})
        kept.append(gate)
    return kept[::-1]


def undoes_itself(gates):
    """Whether part of the evolution is undone later, as in an echo: gates that act on something meet their inverse, or a coupling changes its
    sign. A coupling is added up over each time step, because a formula of fourth order steps back and forth."""
    acting = without_identities(gates)
    return len(cancel_inverse_pairs(acting)) < len(acting) or a_coupling_changes_its_sign(gates)


def without_identities(gates):
    acts = {id(gate.matrix): gate.matrix for gate in gates}
    acts = {key: np.abs(matrix - matrix[0, 0] * np.eye(len(matrix))).max() > 1e-12 for key, matrix in acts.items()}
    return [gate for gate in gates if acts[id(gate.matrix)]]


def a_coupling_changes_its_sign(gates):
    steps_of_pair = {}
    for gate in gates:
        if gate.generator is not None and len(gate.qubits) == 2:
            steps_of_pair.setdefault(gate.qubits, {}).setdefault(gate.time, []).append(gate.generator)
    for steps in steps_of_pair.values():
        different = {tuple(id(generator) for generator in generators): generators for generators in steps.values()}
        row = {key: number for number, key in enumerate(different)}
        actions = np.array([sum(generator.duration * generator.hamiltonian for generator in generators) for generators in different.values()])
        actions = actions.reshape(len(row), -1)[[row[tuple(id(generator) for generator in generators)] for generators in steps.values()]]
        so_far = np.cumsum(actions, axis=0)
        overlap = np.einsum("ij,ij->i", so_far[:-1].conj(), actions[1:]).real
        if (overlap < -1e-9 * np.linalg.norm(so_far[:-1], axis=1) * np.linalg.norm(actions[1:], axis=1)).any():
            return True
    return False


def has_unmarked_echo(gates):
    """Whether a coupling is undone later by a gate that is not the adjoint of the earlier one."""
    origins = {gate.origin for gate in gates}
    alone = without_identities([gate for gate in gates if -gate.origin not in origins])

    def couplings(gates):
        return sum(len(gate.qubits) == 2 for gate in gates)

    return couplings(cancel_inverse_pairs(alone)) < couplings(alone) or a_coupling_changes_its_sign(alone)


def reversed_diagonal_gates(gates):
    """The same evolution with the diagonal gates of every time step in the opposite order."""
    known, reordered = {}, []

    def kind(gate):
        if id(gate.matrix) not in known:
            known[id(gate.matrix)] = is_diagonal(gate.matrix)
        return known[id(gate.matrix)] and gate.generator is not None, gate.time

    for (diagonal, _), run in groupby(gates, kind):
        reordered += reversed(list(run)) if diagonal else run
    return reordered


def group_qubits(gates, active_qubits, qubits_per_group):
    """Put qubits that are strongly coupled into the same group, up to the given size. Gates inside a group cost nothing.

    Groups are merged from small to large, always the pair with the strongest coupling between them. On a square lattice with equal couplings
    and four qubits per group this gives the 2 x 2 plaquettes."""
    strength, coupling = {}, Counter()
    for gate in gates:
        if len(gate.qubits) == 2:
            key = gate.matrix.tobytes()
            if key not in strength:
                strength[key] = entangling_strength(gate.matrix)
            coupling[frozenset(gate.qubits)] += strength[key]
    groups = {(qubit,) for qubit in active_qubits}
    between = Counter()
    for pair, value in coupling.items():
        between[frozenset((qubit,) for qubit in pair)] += value
    unit = max(coupling.values(), default=1) / 1000 or 1       # couplings that differ by less count as equal
    while True:
        allowed = [(len(first) + len(second), -round(between[pair] / unit), sorted(pair)) for pair in between for first, second in [sorted(pair)]
                   if len(first) + len(second) <= qubits_per_group]
        if not allowed:
            return sorted(groups)
        first, second = min(allowed)[2]
        merged = tuple(sorted(first + second))
        groups = (groups - {first, second}) | {merged}
        updated = Counter()
        for pair, value in between.items():
            pair = frozenset(merged if group in (first, second) else group for group in pair)
            if len(pair) == 2:
                updated[pair] += value
        between = updated


def entangling_strength(matrix):
    """Zero for a product of two single-qubit gates; the angle of the rotation for a gate such as exp(-i angle ZZ)."""
    weights = np.linalg.svd(matrix.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4), compute_uv=False) ** 2
    return float(np.arcsin(np.sqrt(max(0.0, 1 - weights[0] / weights.sum()))))


def collect_steps(gates, group_of_qubit):
    """Fuse gates into steps. A gate joins the latest step on its groups whenever no other step lies in between."""
    steps, latest, waiting = [], {}, {}
    for gate in gates:
        groups = tuple(sorted({group_of_qubit[qubit] for qubit in gate.qubits}))
        step = latest.get(groups[0])
        if len(groups) == 1:
            if step is None:
                waiting.setdefault(groups[0], []).append(gate)
            else:
                step.gates.append(gate)
                step.time = max(step.time, gate.time)
        elif step is not None and step is latest.get(groups[1]):
            step.gates.append(gate)
            step.time = max(step.time, gate.time)
        else:
            step = Step(groups, waiting.pop(groups[0], []) + waiting.pop(groups[1], []) + [gate], gate.time)
            steps.append(step)
            latest[groups[0]] = latest[groups[1]] = step
    for group, gates_of_group in waiting.items():
        steps.append(Step((group,), gates_of_group, max(gate.time for gate in gates_of_group)))
    return steps


def product_of_gates(gates, places, dimension):
    """The matrix of several gates on a register of the given dimension; places(qubits) are the positions of the qubits in it."""
    total = np.eye(dimension, dtype=complex)
    for gate in gates:
        total = multiply_by_gate(gate.matrix, places(gate.qubits), total)
    return total


def multiply_by_gate(gate_matrix, positions, matrix):
    """gate * matrix, where the gate acts on `positions` of the register that the rows of the matrix refer to (0 = most significant)."""
    number_of_qubits, count = int(np.log2(len(matrix)) + 0.5), len(positions)
    if number_of_qubits == 2:                    # by far the most frequent case, and small enough for the rearrangement below to be slow
        if count == 1:
            return (gate_matrix @ matrix.reshape(2 ** positions[0], 2, -1)).reshape(matrix.shape)
        return (gate_matrix if positions[0] == 0 else gate_matrix[EXCHANGED]) @ matrix
    tensor = np.moveaxis(matrix.reshape([2] * number_of_qubits + [-1]), positions, range(count))
    shape = tensor.shape
    tensor = (gate_matrix @ tensor.reshape(2 ** count, -1)).reshape(shape)
    return np.moveaxis(tensor, range(count), positions).reshape(matrix.shape)
