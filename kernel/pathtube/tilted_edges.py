"""How much the value in a window depends on the edge of the window.

In a window, the qubits outside are replaced by their mean field (embedded_windows.py). Here their polarization is turned by 45 degrees, to four
sides. This changes the mean field by far more than it is wrong. If the observable hardly notices, it has little to do with what is outside, and so
with the correlations that the mean field leaves out.

The second initial state (second_state.py) answers the same question for the worst case, a state in which something happens everywhere. The edges are
turned in the given state. In a magnet in a weak field, for example, little gets from the edge to the observable, although much would in other
states.

In a strong field this fails. There the energy of a flipped spin is the same everywhere, and the couplings can pass it on from one qubit to the next.
The average polarization outside does not show this, and a tilted one that does not precess in the field cannot flip anything inside. The edges are
therefore turned only if the couplings are stronger than the fields. Strong couplings within a molecule do not help if a flipped spin has to cross
weak ones to get to the next molecule. So every coupling counts as no stronger than the weakest link that is needed to connect the qubits.
"""
import numpy as np

from .embedded_windows import PAULI, EmbeddedWindows

ANGLE = np.pi / 4
SIDES = (0, 1), (0, -1), (1, 1), (1, -1)      # number of the direction at a right angle to the polarization, and sign
SAFETY = 2                       # In 856 random quenches of 20 qubits with windows of up to 12, the errors were then up to 0.6 of the estimate.
SMALL = 1e-3
MOST_FIELD = 1.0                 # by how much the fields on a qubit may exceed its couplings, as an angle. A pulse of 90 degrees has pi/4.


class TiltedSurroundings:
    """The density matrices of the qubits outside, turned to one side."""

    def __init__(self, surroundings, side):
        self.surroundings, self.side = surroundings, side
        self.class_of, self.prepare = surroundings.class_of, surroundings.prepare

    def during(self, site, ends):
        return tilted(self.surroundings.during(site, ends), *self.side)


class Edges:
    """The same windows with four tilted edges."""

    def __init__(self, windows):
        self.windows, self.tilted, self.found = windows, [], {}
        for side in SIDES:
            turned = EmbeddedWindows(windows.without_field, windows.times, surroundings=TiltedSurroundings(windows.surroundings, side))
            turned.conserving = False                      # a tilted field does not conserve the number of ones
            self.tilted.append(turned)

    def updates_needed(self, size):
        return 0 if size in self.found else sum(windows.updates_needed(size) for windows in self.tilted)

    def bytes_needed(self, size):
        return self.tilted[0].bytes_needed(size)

    def influence(self, size):
        """The largest change of the value from a family of windows, with a safety factor, for every time."""
        if size not in self.found:
            self.found[size] = SAFETY * np.max([np.abs(windows.value(size) - self.windows.value(size)) for windows in self.tilted], axis=0)
        return self.found[size]


def edges_of(windows):
    """None for windows without a mean field, and if there are strong fields."""
    if not isinstance(windows, EmbeddedWindows):
        return None
    if windows.edges is None:
        windows.edges = Edges(windows) if couplings_dominate(windows.expectation.evolution.gates) else False
    return windows.edges or None


def weakest_links(couplings):
    """{pair: strength} with strengths that are no larger than that of the weakest link that is needed: qubits that are connected at all are also
    connected by couplings that are at least as strong as this one."""
    molecule, weakest = {}, {}                         # {qubit: qubits connected so far}, {number of a qubit in the molecule: strength}
    for (first, second), strength in sorted(couplings.items(), key=lambda item: -item[1]):
        one, other = (molecule.setdefault(qubit, {qubit}) for qubit in (first, second))
        if one is not other:
            one |= other
            molecule.update(dict.fromkeys(other, one))
            weakest[id(one)] = strength
    return {pair: min(strength, weakest[id(molecule[pair[0]])]) for pair, strength in couplings.items()}


def couplings_dominate(gates):
    """Whether the fields on every qubit are weaker than the sum of its couplings. Both are added up as angles, energy times duration, gate by gate.
    For no qubit and no part of the evolution may the fields be ahead by more than MOST_FIELD, so that a strong field for some time and a series of
    pulses are found as well."""
    strengths, couplings, ahead = strengths_of(gates), {}, {}
    for gate in gates:
        if len(gate.qubits) == 2:
            pair = tuple(sorted(gate.qubits))
            coupling = strengths[id(gate.generator.hamiltonian)][1]
            couplings[pair] = couplings.get(pair, 0.0) + abs(gate.generator.duration) * coupling
    links = weakest_links({pair: strength for pair, strength in couplings.items() if strength})
    for gate in gates:
        fields, coupling = strengths[id(gate.generator.hamiltonian)]
        pair = tuple(sorted(gate.qubits))
        if pair in links:                                                # not if the coupling is switched off, or acts for no time
            coupling *= links[pair] / couplings[pair]
        for qubit, field in zip(gate.qubits, fields):
            ahead[qubit] = max(0.0, ahead.get(qubit, 0.0) + abs(gate.generator.duration) * (field - coupling))
            if ahead[qubit] > MOST_FIELD:
                return False
    return True


def strengths_of(gates):
    """{id(hamiltonian): (strengths of the fields on its qubits, strength of the coupling)}"""
    single, strengths = np.concatenate([np.eye(2)[None], PAULI]) / 2, {}
    for gate in gates:
        hamiltonian = gate.generator.hamiltonian
        if id(hamiltonian) not in strengths:
            if len(gate.qubits) == 1:
                strengths[id(hamiltonian)] = (np.linalg.norm(np.einsum("ij,aji->a", hamiltonian, PAULI)) / 2,), 0.0
            else:
                parts = np.einsum("ijkl,aki,blj->ab", np.reshape(hamiltonian, (2, 2, 2, 2)), single, single).real
                strengths[id(hamiltonian)] = (np.linalg.norm(parts[1:, 0]), np.linalg.norm(parts[0, 1:])), np.linalg.norm(parts[1:, 1:])
    return strengths


def tilted(density, direction, sign):
    """Density matrices whose polarization n becomes n cos(ANGLE) + e sin(ANGLE). The unit vector e is at a right angle to n: as close as possible to
    the diagonal between the three axes, or at a right angle to this as well."""
    polarization = np.einsum("...ij,aji->...a", density, PAULI).real
    diagonal, other = np.ones(3) / np.sqrt(3), np.array([1, -1, 0]) / np.sqrt(2)
    along = np.where(np.linalg.norm(polarization, axis=-1, keepdims=True) > SMALL * SMALL, polarization, [0.0, 0.0, 1.0])
    along = along / np.linalg.norm(along, axis=-1, keepdims=True)
    side = diagonal - along * (along @ diagonal)[..., None]
    side = np.where(np.linalg.norm(side, axis=-1, keepdims=True) > SMALL, side, other - along * (along @ other)[..., None])
    side = side / np.linalg.norm(side, axis=-1, keepdims=True)
    side = np.cross(along, side) if direction else side
    return (np.eye(2) + np.einsum("...a,aij->...ij", np.cos(ANGLE) * polarization + sign * np.sin(ANGLE) * side, PAULI)) / 2
