"""Quantum states that are stored as a list of configurations with their amplitudes, and the two inner loops of the evolution kernel.

A configuration is an integer in which every group of qubits owns a few bits, its label. The label numbers the basis states of the group,
and this basis, the frame of the group, moves with the state (see simulation.py).
"""
import os
import threading
from dataclasses import dataclass

import numpy as np

from . import _compiled_kernel as compiled          # the tests set it to None and compare with the NumPy functions below

SMALLEST_AMPLITUDE = 1e-14
BLOCK_ENTRIES = 2 ** 20          # largest dense block handled at once, in amplitudes


@dataclass
class SparseState:
    configurations: np.ndarray   # sorted, without repetitions
    amplitudes: np.ndarray

    def __len__(self):
        return self.configurations.size

    def squared_norm(self):
        return float(np.sum(np.abs(self.amplitudes) ** 2))

    def amplitudes_at(self, configurations):
        """The amplitudes of the given configurations, zero for those that are not stored."""
        if len(self) == 0:
            return np.zeros(configurations.size, dtype=complex)
        position = np.minimum(np.searchsorted(self.configurations, configurations), len(self) - 1)
        return np.where(self.configurations[position] == configurations, self.amplitudes[position], 0)

    def subset(self, chosen):
        return SparseState(self.configurations[chosen], self.amplitudes[chosen])


@dataclass
class Selection:
    """The configurations kept in one step. The overlaps are with the backward state."""
    state: SparseState
    candidate_norm: float
    kept_norm: float
    candidate_overlap: complex
    kept_overlap: complex


MAX_QUBITS = 62                  # a configuration is stored in 64 bits
settings_of_this_thread = threading.local()


def number_of_threads():
    """Threads of the compiled kernel: the environment variable PATHTUBE_THREADS, by default the number of cores, at most 8. It is one while
    several windows are computed at the same time."""
    if getattr(settings_of_this_thread, "single", False):
        return 1
    return max(1, int(os.environ.get("PATHTUBE_THREADS") or min(8, os.cpu_count() or 1)))


def overlap(bra, ket):
    """<bra|ket>"""
    return np.vdot(bra.amplitudes_at(ket.configurations), ket.amplitudes)


def add_states(states):
    if not states:
        return SparseState(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=complex))
    configurations, position = np.unique(np.concatenate([state.configurations for state in states]), return_inverse=True)
    amplitudes = np.concatenate([state.amplitudes for state in states])
    total = np.bincount(position, amplitudes.real, configurations.size) + 1j * np.bincount(position, amplitudes.imag, configurations.size)
    return SparseState(configurations, total)


def largest(scores, count):
    """Positions of the `count` largest scores, in increasing order. Scores that agree in about six digits count as equal, and the first ones of
    them are taken: rounding errors must not choose between configurations that are equally important by symmetry."""
    if scores.size <= count:
        return np.arange(scores.size)
    dropped = 33           # of the 52 bits after the leading one; the compiled kernel does the same
    scores = (np.ascontiguousarray(scores, dtype=float).view(np.uint64) + np.uint64(1 << (dropped - 1))) >> np.uint64(dropped)
    threshold = np.partition(scores, scores.size - count)[scores.size - count]
    above = np.nonzero(scores > threshold)[0]
    return np.sort(np.concatenate([above, np.nonzero(scores == threshold)[0][:count - above.size]]))


class Layout:
    """Which bits of a configuration belong to which group of qubits."""

    def __init__(self, groups):
        self.groups = groups
        self.widths = [len(group) for group in groups]
        self.shifts = [int(shift) for shift in np.cumsum([0] + self.widths[:-1])]
        if sum(self.widths) > MAX_QUBITS:
            raise NotImplementedError(f"{sum(self.widths)} qubits take part in the evolution; this version handles up to {MAX_QUBITS}")

    def labels(self, configurations, groups):
        """The joint label of one or two groups, the first group being the most significant."""
        joint = np.zeros(configurations.size, dtype=np.int64)
        for group in groups:
            width = self.widths[group]
            joint = (joint << width) | ((configurations >> self.shifts[group]) & ((1 << width) - 1))
        return joint

    def bits(self, groups):
        """The configuration bits that belong to every joint label of the groups."""
        joint = np.arange(self.dimension(groups), dtype=np.int64)
        bits = np.zeros_like(joint)
        for group in reversed(groups):
            width = self.widths[group]
            bits |= (joint & ((1 << width) - 1)) << self.shifts[group]
            joint >>= width
        return bits

    def dimension(self, groups):
        return 2 ** sum(self.widths[group] for group in groups)

    def blocks(self, state, groups):
        """The state as dense blocks (environments, matrix): one row per setting of all other groups, one column per joint label."""
        if len(state) == 0:
            return
        mask = int(np.bitwise_or.reduce(self.bits(groups)))
        environments, row = np.unique(state.configurations & ~np.int64(mask), return_inverse=True)
        column, dimension = self.labels(state.configurations, groups), self.dimension(groups)
        rows_per_block = max(1, BLOCK_ENTRIES // dimension)
        order = np.argsort(row, kind="stable") if environments.size > rows_per_block else None
        for start in range(0, environments.size, rows_per_block):
            stop = min(start + rows_per_block, environments.size)
            if order is None:
                members = slice(None)
            else:
                low, high = np.searchsorted(row, [start, stop], sorter=order)
                members = order[low:high]
            block = np.zeros((stop - start, dimension), dtype=complex)
            block[row[members] - start, column[members]] = state.amplitudes[members]
            yield environments[start:stop], block

    def apply(self, state, groups, matrix):
        """The operator `matrix` on the joint labels of the groups, applied to the state."""
        bits, configurations, amplitudes = self.bits(groups), [], []
        for environments, block in self.blocks(state, groups):
            result = block @ matrix.T
            row, column = np.nonzero(np.abs(result) > SMALLEST_AMPLITUDE)
            configurations.append(environments[row] | bits[column])
            amplitudes.append(result[row, column])
        if not configurations:
            return state
        configurations, amplitudes = np.concatenate(configurations), np.concatenate(amplitudes)
        order = np.argsort(configurations)
        return SparseState(configurations[order], amplitudes[order])

    # ---- the two inner loops: compiled, and in NumPy for the tests --------------------------------------------------------------------

    def apply_and_select(self, state, groups, matrix, count, backward=None, observable_weight=0.0):
        """Apply `matrix` to the joint labels of the groups and keep `count` configurations. The score of a configuration is its
        probability, plus `observable_weight` times its share of |backward* forward| if the backward state is given."""
        if compiled is None:
            return self._apply_and_select_numpy(state, groups, matrix, count, backward, observable_weight)
        backward = SparseState(np.zeros(0, np.int64), np.zeros(0, complex)) if backward is None else backward
        configurations, amplitudes, *totals = compiled.apply_and_select(
            state.configurations, state.amplitudes, [self.shifts[g] for g in groups], [self.widths[g] for g in groups], matrix, count,
            backward.configurations, backward.amplitudes, observable_weight, number_of_threads())
        return Selection(SparseState(configurations, amplitudes), *totals)

    def _apply_and_select_numpy(self, state, groups, matrix, count, backward, observable_weight):
        candidate = self.apply(state, groups, matrix)
        probability, products = np.abs(candidate.amplitudes) ** 2, np.zeros(len(candidate), dtype=complex)
        score = probability
        if backward is not None:
            products = backward.amplitudes_at(candidate.configurations).conj() * candidate.amplitudes
            weights = np.abs(products)
            if observable_weight > 0 and weights.sum() > 0:
                score = probability / probability.sum() + observable_weight * weights / weights.sum()
        chosen = largest(score, count)
        return Selection(candidate.subset(chosen), float(probability.sum()), float(probability[chosen].sum()), complex(products.sum()),
                         complex(products[chosen].sum()))

    def reduced_density_matrices(self, state, groups, matrix):
        """The reduced density matrices of the two groups after `matrix` has been applied to them."""
        first, second = (self.dimension((group,)) for group in groups)
        density = self.density_matrix(state, groups)
        occupied = np.nonzero(density.diagonal().real > 0)[0]
        matrix = matrix[:, occupied]
        left, right = ((matrix @ density[np.ix_(occupied, occupied)]).reshape(first, second, -1), matrix.reshape(first, second, -1).conj())
        by_second, by_first = right.transpose(1, 0, 2).reshape(second, -1), left.transpose(1, 0, 2).reshape(second, -1)
        return left.reshape(first, -1) @ right.reshape(first, -1).T, by_first @ by_second.T

    def density_matrix(self, state, groups):
        """The joint reduced density matrix of the groups, in their frames."""
        if compiled is None:
            return self._density_matrix_numpy(state, groups)
        return compiled.density_matrix(state.configurations, state.amplitudes, [self.shifts[g] for g in groups],
                                       [self.widths[g] for g in groups], number_of_threads())

    def _density_matrix_numpy(self, state, groups):
        return sum(block.T @ block.conj() for _, block in self.blocks(state, groups))
