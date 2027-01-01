"""The evolution kernel and the tracking engine.

The state is kept on a limited number of configurations. Every group of qubits is described in its own frame, the eigenvectors of its
reduced density matrix, which is updated after every step and keeps the state on few configurations. Three passes give the expectation
value and what belongs to it:

1. forward: evolve the state, keep the configurations with the largest amplitudes, store the frames;
2. backward: apply the observable to the final state and carry the result back through the stored frames;
3. forward again in the same frames: choose the configurations with both amplitudes, and read off with the backward amplitudes how
   much every omission moves the expectation value.
"""
from dataclasses import dataclass, field

import numpy as np

from .compiler import product_of_gates
from .derivatives import derivative_of_product
from .sparse_state import Layout, SparseState, add_states, largest, overlap

MOST_ENTRIES_OF_A_STRING = 256   # configurations per configuration of the state while a Pauli string on many groups is applied
EQUAL_EIGENVALUES = 1e-8          # eigenvalues of a density matrix that are closer to each other count as equal


@dataclass
class Trajectory:
    """The state after every step (entry 0 is the initial state), and what was discarded on the way."""
    states: list = field(default_factory=list)
    discarded_weight: float = 0.0
    value_shift: float = 0.0             # first-order change of the expectation value caused by all omissions

    def keep(self, selection):
        """The kept part of a step, normalized; what was discarded is recorded."""
        scale = 1 / np.sqrt(selection.kept_norm)
        if selection.kept_norm < selection.candidate_norm:
            self.discarded_weight += 1 - selection.kept_norm / selection.candidate_norm
            self.value_shift += 2 * float((scale * selection.kept_overlap - selection.candidate_overlap).real)
        return SparseState(selection.state.configurations, scale * selection.state.amplitudes)


class Simulation:
    def __init__(self, groups, steps, initial_state, observable):
        self.layout, self.steps = Layout(groups), steps
        # The identity in the observable is added at the end: it has no truncation error, and must not influence what is kept.
        self.constant = observable.terms.get((), 0.0).real
        self.observable = observable - self.constant
        self.observable_error = 0.0      # bound on what was neglected when the observable was applied
        self.position = {qubit: (index, place) for index, group in enumerate(groups) for place, qubit in enumerate(group)}
        self.initial_frames = [self._product_frame(group, initial_state) for group in groups]
        self.known_matrices = {}         # many steps consist of the same gates
        self.step_matrices = [self._step_matrix(step) for step in steps]
        self.frames_after_step = None    # per step: frames of its groups after the step
        self.transfer_matrices = None    # see transfers()

    # ---- matrices of the steps ------------------------------------------------------------------------------------------------------

    @staticmethod
    def _product_frame(group, initial_state):
        """A basis of the group whose first vector is the initial state."""
        frame = np.ones((1, 1), dtype=complex)
        for qubit in group:
            zero, one = initial_state.single_qubit_states[qubit]
            frame = np.kron(frame, np.array([[zero, -np.conj(one)], [one, np.conj(zero)]]))
        return frame

    def places(self, qubits, groups):
        """Positions of the qubits in the joint register of the groups."""
        offsets = dict(zip(groups, np.cumsum([0] + [self.layout.widths[group] for group in groups[:-1]])))
        return [int(offsets[self.position[qubit][0]]) + self.position[qubit][1] for qubit in qubits]

    def _step_matrix(self, step):
        dimension = self.layout.dimension(step.groups)
        key = dimension, tuple((gate.matrix.tobytes(), *self.places(gate.qubits, step.groups)) for gate in step.gates)
        if key not in self.known_matrices:
            self.known_matrices[key] = product_of_gates(step.gates, lambda qubits: self.places(qubits, step.groups), dimension)
        return self.known_matrices[key]

    def transfers(self):
        """For every step, its matrix between the old and the new frames; None if only the frame moves. These matrices take much memory, so they
        are kept during the three passes only, and computed again if they are needed later."""
        if self.transfer_matrices is not None:
            yield from self.transfer_matrices
            return
        frames = list(self.initial_frames)
        for step, matrix, new_frames in zip(self.steps, self.step_matrices, self.frames_after_step):
            yield transfer_matrix(times_product(matrix, *(frames[group] for group in step.groups)), new_frames) if len(step.groups) == 2 else None
            for group, frame in zip(step.groups, new_frames):
                frames[group] = frame

    def frames_at(self, number_of_steps):
        """The frames of all groups after the given number of steps."""
        frames = list(self.initial_frames)
        for step, new_frames in zip(self.steps[:number_of_steps], self.frames_after_step):
            for group, frame in zip(step.groups, new_frames):
                frames[group] = frame
        return frames

    # ---- the three passes -----------------------------------------------------------------------------------------------------------

    def initial_sparse_state(self):
        return SparseState(np.zeros(1, dtype=np.int64), np.ones(1, dtype=complex))

    def find_frames(self, max_configurations, after_step=None):
        """First pass. Returns a trajectory that holds the final state only; `after_step(index, state, frames, discarded_weight)` is called
        after every step if given."""
        frames, state, trajectory = list(self.initial_frames), self.initial_sparse_state(), Trajectory()
        self.frames_after_step, self.transfer_matrices = [], []
        for index, (step, matrix) in enumerate(zip(self.steps, self.step_matrices)):
            if len(step.groups) == 1:
                new_frames, transfer = [matrix @ frames[step.groups[0]]], None
            else:
                old_frames = [frames[group] for group in step.groups]
                into_bare = times_product(matrix, *old_frames)
                densities = self.layout.reduced_density_matrices(state, step.groups, into_bare)
                new_frames = [natural_frame(density, frame) for density, frame in zip(densities, old_frames)]
                transfer = transfer_matrix(into_bare, new_frames)
                state = trajectory.keep(self.layout.apply_and_select(state, step.groups, transfer, max_configurations))
            for group, frame in zip(step.groups, new_frames):
                frames[group] = frame
            self.frames_after_step.append(new_frames)
            if after_step is None:                               # otherwise this is the only pass
                self.transfer_matrices.append(transfer)
            if after_step is not None:
                after_step(index, state, frames, trajectory.discarded_weight)
        trajectory.states.append(state)
        return trajectory

    def carry_observable_back(self, final_state, max_configurations):
        """Second pass. Returns the backward state at every step, on the same time slices as the forward trajectory."""
        state = self.apply_observable(final_state, self.frames_at(len(self.steps)), max_configurations)
        return [*self._carried_back(state, 0, len(self.steps), max_configurations)][::-1] + [state]

    def _carried_back(self, state, first, last, max_configurations):
        """The backward states before the steps last - 1, ..., first, from the one after them."""
        for index in reversed(range(first, last)):
            transfer = self.transfer_matrices[index]
            if transfer is not None:
                state = self.layout.apply_and_select(state, self.steps[index].groups, transfer.conj().T, max_configurations).state
            yield state

    def carry_observable_back_in_parts(self, final_state, max_configurations, steps_per_part):
        """Second pass with little memory: only the backward states between the parts are kept, and those within a part are computed again when the
        third pass gets there. Returns the backward state at the end, and an iterator over all of them."""
        state, boundaries = self.apply_observable(final_state, self.frames_at(len(self.steps)), max_configurations), {}
        at_the_end = boundaries[len(self.steps)] = state
        for index, state in zip(reversed(range(len(self.steps))), self._carried_back(state, 0, len(self.steps), max_configurations)):
            if index % steps_per_part == 0:
                boundaries[index] = state

        def in_order():
            yield boundaries[0]
            for first in range(0, len(self.steps), steps_per_part):
                last = min(first + steps_per_part, len(self.steps))
                within = [*self._carried_back(boundaries[last], first + 1, last, max_configurations)]
                while within:
                    yield within.pop()
                yield boundaries.pop(last)

        return at_the_end, in_order()

    def follow_path_tube(self, backward, max_configurations, observable_weight, keep_states=True):
        """Third pass. A configuration is scored by its probability plus `observable_weight` times its share of |backward* forward|. `backward` are
        the backward states, beginning with the one before the first step."""
        state, trajectory, backward = self.initial_sparse_state(), Trajectory(), iter(backward)
        next(backward)
        trajectory.states.append(state)
        for step, transfer, backward_state in zip(self.steps, self.transfers(), backward):
            if transfer is not None:
                state = trajectory.keep(self.layout.apply_and_select(state, step.groups, transfer, max_configurations, backward_state,
                                                                     observable_weight))
            if not keep_states:
                trajectory.states.clear()
            trajectory.states.append(state)
        return trajectory

    # ---- observables ----------------------------------------------------------------------------------------------------------------

    def _observable_parts(self, state, frames):
        """observable |state> as a list of sparse states, one for every set of groups on which its terms act; without the identity."""
        within_two_groups, wider = {}, []
        for string, coefficient in self.observable.terms.items():
            groups = tuple(sorted({self.position[qubit][0] for qubit, _ in string}))
            if len(groups) > 2:
                wider.append((string, coefficient, groups))
            else:
                within_two_groups.setdefault(groups, {})[string] = coefficient
        for groups, terms in within_two_groups.items():
            qubits = [qubit for group in groups for qubit in self.layout.groups[group]]
            yield self.layout.apply(state, groups, self._in_frames(type(self.observable)(terms).matrix(qubits), groups, frames))
        for string, coefficient, groups in wider:
            part = SparseState(state.configurations, coefficient * state.amplitudes)
            for group in groups:
                letters = {(qubit, letter) for qubit, letter in string if self.position[qubit][0] == group}
                matrix = type(self.observable)({tuple(sorted(letters)): 1}).matrix(self.layout.groups[group])
                part = self.layout.apply(part, (group,), self._in_frames(matrix, (group,), frames))
                part, neglected = shortened(part, MOST_ENTRIES_OF_A_STRING * max(1024, len(state)))
                self.observable_error += neglected
            yield part

    @staticmethod
    def _in_frames(matrix, groups, frames):
        frame = frames[groups[0]] if len(groups) == 1 else np.kron(frames[groups[0]], frames[groups[1]])
        return frame.conj().T @ matrix @ frame

    def apply_observable(self, state, frames, max_configurations):
        """observable |state>, on at most `max_configurations` configurations. The parts are added up one by one to save memory."""
        total = add_states([])
        for part in self._observable_parts(state, frames):
            total, _ = shortened(add_states([total, part]), 4 * max_configurations)
        return shortened(total, max_configurations)[0]

    def expectation_value(self, state, frames):
        return self.constant + float(sum(overlap(state, part).real for part in self._observable_parts(state, frames)))

    # ---- derivatives ----------------------------------------------------------------------------------------------------------------

    def derivative(self, forward, backward, perturbation_matrices):
        """d<O>/d(strength) when `strength * perturbation` is added to the Hamiltonian from which the gates were made.
        perturbation_matrices: {qubits: matrix}."""
        changes = ((index, self._change_of_step(index, forward, perturbation_matrices)) for index in range(len(self.steps)))
        return sum(2 * float(overlap(backward[index + 1], change).real) for index, change in changes if change is not None)

    def derivative_forward(self, forward, perturbation_matrices, max_configurations):
        """The same derivative without the backward states: the change of the state is carried forward to the observable. Also returns whether
        nothing of the change was left out."""
        change, complete = add_states([]), True
        for index, (step, transfer) in enumerate(zip(self.steps, self.transfers())):
            if transfer is not None and len(change):
                selection = self.layout.apply_and_select(change, step.groups, transfer, max_configurations)
                change, complete = selection.state, complete and selection.kept_norm >= selection.candidate_norm
            new = self._change_of_step(index, forward, perturbation_matrices)
            if new is not None:
                change, neglected = shortened(add_states([change, new]), max_configurations)
                complete = complete and neglected == 0
        parts = self._observable_parts(forward[-1], self.frames_at(len(self.steps)))
        return 2 * float(sum(overlap(part, change).real for part in parts)), complete

    def _change_of_step(self, index, forward, perturbation_matrices):
        """How the state after this step changes if only the gates of this step are perturbed; None if they do not change."""
        step = self.steps[index]
        change = derivative_of_product(step.gates, lambda qubits: self.places(qubits, step.groups), len(self.step_matrices[index]),
                                       perturbation_matrices)
        if change is None:
            return None
        frames = dict(zip(step.groups, self.frames_after_step[index]))
        generator = self._in_frames(change @ self.step_matrices[index].conj().T, step.groups, frames)
        return self.layout.apply(forward[index + 1], step.groups, generator)


def shortened(state, max_configurations):
    """The largest amplitudes of the state, and the norm of what was neglected."""
    if len(state) <= max_configurations:
        return state, 0.0
    kept = state.subset(largest(np.abs(state.amplitudes), max_configurations))
    return kept, float(np.sqrt(max(0.0, state.squared_norm() - kept.squared_norm())))


def times_product(matrix, first, second):
    """matrix * (first tensor second)"""
    tensor = matrix.reshape(-1, len(first), len(second)) @ second
    return (tensor.transpose(0, 2, 1) @ first).transpose(0, 2, 1).reshape(matrix.shape)


def transfer_matrix(into_bare, new_frames):
    """The matrix of a step between the old and the new frames; `into_bare` leads from the old frames to the bare basis."""
    return times_product(into_bare.conj().T, *new_frames).conj().T


def natural_frame(density_matrix, previous_frame):
    """Eigenvectors of the reduced density matrix, largest eigenvalue first.

    Written in the previous frame, the density matrix falls into blocks when the evolution conserves something, such as the number of excited
    qubits. The blocks are diagonalized one by one: equal eigenvalues in different blocks would otherwise mix them, and the state would leave
    the few configurations that the conservation law allows."""
    density = previous_frame.conj().T @ density_matrix @ previous_frame
    density = (density + density.conj().T) / 2
    connected = np.abs(density) > 1e-13
    values, vectors, places, left = [], [], [], set(range(len(density)))
    while left:
        block, frontier = set(), {min(left)}
        while frontier:
            block |= frontier
            frontier = set(np.nonzero(connected[list(frontier)].any(axis=0))[0].tolist()) - block
        left -= block
        block = np.array(sorted(block))
        found, inside = np.linalg.eigh(density[np.ix_(block, block)])
        for equal in np.split(np.arange(len(block)), np.nonzero(np.diff(found) > EQUAL_EIGENVALUES)[0] + 1):
            for vector, place in settled_basis(inside[:, equal]):
                vectors.append(np.zeros(len(density), dtype=complex))
                vectors[-1][block] = vector
                values.append(found[equal].mean())
                places.append(block[place])
    # Equal eigenvalues of different blocks are put in the order of the previous frame.
    order = np.argsort(-np.array(values), kind="stable")
    level = np.concatenate([[0], np.cumsum(-np.diff(np.array(values)[order]) > EQUAL_EIGENVALUES)])
    order = order[np.lexsort((np.array(places)[order], level))]
    return previous_frame @ np.array(vectors)[order].T


def settled_basis(vectors):
    """An orthonormal basis of the space of these columns, as [(vector, place of its largest entry)]. It depends on the space alone. The
    eigenvectors of equal eigenvalues do not: rounding errors choose them, and these change with the number of threads of the linear algebra."""
    projector, basis = vectors @ vectors.conj().T, []
    for _ in range(vectors.shape[1]):
        weights = projector.diagonal().real
        place = int(np.argmax(weights > weights.max() - 1e-6))          # the first one of equal weights
        vector = projector[:, place] / np.sqrt(weights[place])
        projector = projector - np.outer(vector, vector.conj())
        basis.append((vector, place))
    return basis
