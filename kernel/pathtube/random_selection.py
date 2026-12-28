"""Random selection of configurations in two copies, for circuits whose complete state does not fit into memory.

The circuit is divided into pieces, each of which acts only on as many qubits as fit into memory. For all other qubits, a piece leaves the
configuration as it is, so the state falls into blocks that evolve one by one. Between two pieces, a configuration with amplitude c is kept with
the probability p = min(1, |c| / threshold), and its amplitude becomes c / p, which is right on average. This is done twice, independently. The
value <A| O |B> of the two copies A and B is therefore right on average as well, and in a state that is spread over all configurations it
scatters little. The scatter grows quickly with the number of selections, so there are at most two.
"""
import warnings

import numpy as np

from .compiler import cancel_inverse_pairs, keep_causal_cone
from .evolution import Evolution, Gate
from .operators import ProductState
from .sparse_state import number_of_threads
from .state_vector import StateVector, TooLarge, bytes_needed, masks

MOST_PIECES = 3
MOST_QUBITS = 62                         # one bit of a 64-bit number for each
BYTES_PER_AMPLITUDE_OF_A_PIECE = 96      # two blocks, the observable applied to one of them, the numbers for the selection, and both copies
CONFIGURATIONS_PER_AMPLITUDE = 0.25      # of a piece; more than twice as many do not fit into memory


def qubits_in_memory(memory_limit):
    return int(np.log2(max(1.0, memory_limit / BYTES_PER_AMPLITUDE_OF_A_PIECE)))


def executable(gates, qubits):
    """The positions of the gates that can be applied when only these qubits are available."""
    blocked, positions = set(), []
    for position, acts_on in enumerate(gates):
        if qubits.issuperset(acts_on) and blocked.isdisjoint(acts_on):
            positions.append(position)
        else:
            blocked.update(acts_on)
    return positions


def divide(gates, size):
    """Sets of at most `size` qubits, on which the gates (given by the qubits they act on) can be applied one set after another. Every set grows
    qubit by qubit to hold as many of the remaining gates as possible."""
    pieces = []
    while gates:
        if len(pieces) == MOST_PIECES:
            raise TooLarge("the circuit cannot be divided into a few pieces that fit into memory_limit")
        qubits, best = set().union(*gates), None
        if len(qubits) <= size:
            return pieces + [sorted(qubits)]
        for start in sorted(qubits):
            chosen = {start}
            while len(chosen) < size:
                neighbours = set().union(*(gate for gate in gates if chosen.intersection(gate))) - chosen
                chosen.add(max(sorted(neighbours or qubits - chosen), key=lambda qubit: len(executable(gates, chosen | {qubit}))))
            done = executable(gates, chosen)
            if best is None or len(done) > len(best[1]):
                best = chosen, done
        if not best[1]:
            raise TooLarge("the observable acts on more qubits than fit into memory_limit")
        pieces.append(sorted(best[0]))
        done = set(best[1])
        gates = [gate for position, gate in enumerate(gates) if position not in done]
    return pieces


class TwoCopies:
    """One circuit after another on the same qubits, with gates in the same places. They share the division into pieces."""

    def __init__(self, memory_limit, configurations=None):
        self.size = qubits_in_memory(memory_limit)
        self.configurations = max(1, int(CONFIGURATIONS_PER_AMPLITUDE * 2 ** self.size))
        if configurations and configurations > 2 * self.configurations:
            warnings.warn(f"{2 * self.configurations} configurations instead of {int(configurations)} fit into memory_limit", stacklevel=2)
        self.configurations = min(int(configurations), 2 * self.configurations) if configurations else self.configurations
        self.pieces = None
        self.scatter = 0.0               # an upper bound of the standard deviation of value(); with three pieces, an estimate of it

    def value(self, problem, generator):
        """An estimate of the expectation value that is right on average. `problem` is an ExpectationValue."""
        number, observable = problem.initial_state.number_of_qubits, problem.observable - problem.constant
        if number > MOST_QUBITS:
            raise TooLarge(f"random selection works for up to {MOST_QUBITS} qubits")
        support = tuple(observable.support())
        gates, bits = self.with_simple_initial_state(problem)
        gates = keep_causal_cone(cancel_inverse_pairs(gates), observable)
        parts = self.assign(gates, support)
        if parts is None:
            self.pieces = divide([gate.qubits for gate in gates if len(gate.qubits) == 2] + [support], self.size)
            parts = self.assign(gates, support)
        copies, variance = [(np.array([bits], dtype=np.int64), np.ones(1, dtype=complex))], 0.0
        for qubits, part in zip(self.pieces[:-1], parts[:-1]):
            piece = Piece(problem, qubits, part)
            copies, spreads = zip(*[piece.select(copy, self.configurations, generator) for copy in (copies * 2)[:2]])
            # The value is <a| W |b> with W for the rest of the circuit with the observable. Independent errors of a with the variances v_x change
            # it by the sum of v_x |(W b)_x|^2, at most max(v) |b|^2. The errors of both together add the sum of |W_xy|^2 v_x v'_y, at most
            # |v| |v'|, because the rows and columns of |W|^2 add up to at most 1.
            (largest, norm, length), (largest_other, norm_other, length_other) = spreads
            variance += largest * norm_other + largest_other * norm + length * length_other
        self.scatter = float(sum(abs(coefficient) for coefficient in observable.terms.values()) * np.sqrt(variance))
        return problem.constant + Piece(problem, self.pieces[-1], parts[-1]).overlap(*(copies * 2)[:2], observable)

    @staticmethod
    def with_simple_initial_state(problem):
        """The gates, starting with those that prepare the initial state from a configuration, and this configuration."""
        gates, bits = [], 0
        for qubit, state in enumerate(problem.initial_state.single_qubit_states):
            if abs(state[0]) < 1e-14:
                bits |= 1 << qubit
            elif abs(state[1]) > 1e-14:
                gates.append(Gate(np.array([[state[0], -np.conj(state[1])], [state[1], np.conj(state[0])]]), (qubit,)))
        return gates + list(problem.evolution.gates), bits

    def assign(self, gates, support):
        """The gates of every piece; None if the pieces do not hold all of them."""
        parts, last = [], len(self.pieces or ()) - 1
        for number, qubits in enumerate(self.pieces or ()):
            done = set(executable([gate.qubits for gate in gates], set(qubits)))
            parts.append([gate for position, gate in enumerate(gates) if position in done])
            gates = [gate for position, gate in enumerate(gates) if position not in done]
        return parts if parts and not gates and set(self.pieces[last]).issuperset(support) else None


class Piece:
    """The part of a circuit that acts on some of the qubits."""

    def __init__(self, problem, qubits, gates):
        self.qubits, self.number = qubits, {qubit: index for index, qubit in enumerate(qubits)}
        self.mask = np.int64(sum(1 << qubit for qubit in qubits))
        self.gates = [gate.relabelled(self.number) for gate in gates]
        zeros = ProductState([np.array([1, 0], dtype=complex)] * max(2, len(qubits)))
        self.state = StateVector(type(problem)(problem.observable.__class__(), zeros, Evolution(self.gates and [
            gate.changed(time=0.0) for gate in self.gates])), keep_all=True)

    def blocks(self, copy):
        """The configurations of the other qubits, with where the block of each one is."""
        environments, block = np.unique(copy[0] & ~self.mask, return_inverse=True)
        order = np.argsort(block, kind="stable")
        return environments, np.split(order, np.searchsorted(block[order], np.arange(1, environments.size)))

    def evolved(self, copy, members):
        """The amplitudes of one block after the gates."""
        index = np.zeros(members.size, dtype=np.int64)
        for place, qubit in enumerate(self.qubits):
            index |= (copy[0][members] >> qubit & 1) << place
        amplitudes = np.zeros(self.state.basis.size, dtype=complex)
        amplitudes[index] = copy[1][members]
        self.state.apply(amplitudes, self.gates)
        return amplitudes

    def select(self, copy, configurations, generator):
        """The selected configurations after the gates, and three numbers about the variances that the selection gives to the amplitudes: the
        largest of them, the squared norm of the amplitudes, and the length of the vector of the variances."""
        environments, members = self.blocks(copy)
        # At most this many configurations are kept on average, because the sum of |c| is at most sqrt(number of amplitudes * squared norm).
        norm = float(np.sum(np.abs(copy[1]) ** 2))
        threshold = np.sqrt(environments.size * self.state.basis.size * norm) / configurations
        largest, squares, kept = 0.0, 0.0, [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=complex))]
        for environment, block in zip(environments, members):
            amplitudes = self.evolved(copy, block)
            size = np.abs(amplitudes)
            variances = size * np.maximum(0.0, threshold - size)
            largest, squares = max(largest, float(variances.max())), squares + float(np.sum(variances ** 2))
            index = np.nonzero(generator.random(size.size) * threshold < size)[0]
            labels = np.full(index.size, environment, dtype=np.int64)
            for place, qubit in enumerate(self.qubits):
                labels |= (index >> place & 1) << qubit
            kept.append((labels, amplitudes[index] * np.maximum(1, threshold / size[index])))
        return tuple(np.concatenate(column) for column in zip(*kept)), (largest, norm, np.sqrt(squares))

    def overlap(self, first, second, observable):
        strings = list(observable.terms)
        flips, signs = masks([tuple((self.number[qubit], letter) for qubit, letter in string) for string in strings])
        coefficients, total = [observable.terms[string].real for string in strings], 0.0
        (environments, members), (others, partners) = self.blocks(first), self.blocks(second)
        for environment, block in zip(environments, members):
            position = np.searchsorted(others, environment)
            if position < others.size and others[position] == environment:
                bra, ket = self.evolved(first, block), self.evolved(second, partners[position])
                total += float(np.vdot(bra, self.state.basis.apply_strings(ket, flips, signs, coefficients, number_of_threads())).real)
        return total
