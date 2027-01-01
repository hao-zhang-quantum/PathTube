"""Windows in the mean field of their surroundings.

A window cuts the couplings to the qubits outside. Leaving them out would mean that there is nothing around the window. Here every cut coupling acts
on the qubit inside, averaged over the state of the qubit outside: a gate exp(-i t H) on both becomes exp(-i t h) with h = Tr_outside(H rho), where
rho is the density matrix of the qubit outside at that time. What is neglected are the correlations between the inside and the outside.

The density matrices come from small windows around the qubits outside. These are embedded in the same way, with density matrices from the round
before, and at first with the initial state. A window that holds everything cuts nothing, and stays as it is.

This is done for Ising couplings, through which a qubit outside acts like a field with a fixed axis. If two qubits can exchange their states, a
flipped spin gets into a window without any mean field. Then the field makes the values more accurate, but it would hide from the second initial state
(second_state.py) and from tilted edges (tilted_edges.py) how much is missing.
"""
from copy import copy
from threading import Lock

import numpy as np

from .evolution import Evolution, Gate, Generator
from .gate_table import conserve_ones
from .operators import ProductState
from .state_vector import Known
from .window_problems import WindowProblems
from .windows import sites_of

ROUNDS = 1                       # more of them change the values in windows of 16 sites by less than 1e-4
SITES_AROUND_A_QUBIT = 9         # in the small windows; with 13 of them, the errors are the same
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
SMALL = 1e-6
DIGITS = 12                      # fields are the same if the angles of their gates agree up to here
MOST_COUPLINGS = 12              # of a qubit. With more of them, a window cuts nearly all of its couplings (see left_out.py)


def can_be_embedded(windows):
    couplings, gates = couplings_of(windows), windows.expectation.evolution.gates
    return max(map(len, couplings.values()), default=0) <= MOST_COUPLINGS and all(gate.generator for gate in gates) and have_one_axis(gates)


def have_one_axis(gates):
    """Whether every qubit takes part in all of its couplings with the same Pauli matrix, or the same combination of Pauli matrices."""
    axes, known = {}, {}
    for gate in gates:
        if len(gate.qubits) == 2:
            hamiltonian = gate.generator.hamiltonian
            if id(hamiltonian) not in known:
                coupling = np.einsum("ijkl,aki,blj->ab", np.reshape(hamiltonian, (2, 2, 2, 2)), PAULI, PAULI).real
                first, strengths, second = np.linalg.svd(coupling)
                known[id(hamiltonian)] = strengths, first[:, 0], second[0]
            strengths, *directions = known[id(hamiltonian)]
            if strengths[1] > SMALL * strengths[0]:
                return False
            for qubit, direction in zip(gate.qubits, directions):
                if strengths[0] > 0 and abs(axes.setdefault(qubit, direction) @ direction) < 1 - SMALL:
                    return False
    return True


def couplings_of(windows):
    """{site: [((first qubit, second qubit), kind, the other site)]}"""
    couplings = {}
    for first, pairs in windows.kinds_from.items():
        for qubits, kind in pairs:
            if len(qubits) == 2:
                for site, other in (qubits, qubits[::-1]):
                    couplings.setdefault(site, []).append((qubits, kind, other))
    return couplings


class EmbeddedWindows(WindowProblems):
    """The same problems as `windows`, with the mean field of the surroundings. A derivative leaves the field as it is. Like the parts of the
    perturbation outside of the windows, the change of the field matters less and less as they grow."""

    def __init__(self, windows, times=None, rounds=ROUNDS, surroundings=None):
        self.__dict__.update(windows.__dict__)
        self.without_field, self.times = windows, windows.times if times is None else times
        self.solved, self.posed, self.entanglement, self.values, self.products, self.known_labels = {}, {}, {}, {}, {}, {}
        self.table, self.couplings, self.surroundings = copy(windows.table), couplings_of(windows), surroundings or Surroundings(windows, rounds)
        self.transitions, self.known_changes = {}, Known(windows.memory_limit)         # those of `windows` belong to other gates
        self.labels = {}                   # (kind of a cut coupling, whether the first qubit is inside, class of the qubit outside) -> label
        self.examples = {}                 # label -> what gates_of_a_field() returns
        self.fields = {}                   # label -> (the numbers of its matrices in the table, the gates on a qubit 0), always the same objects
        self.edges = None                  # see tilted_edges.py
        self.lock_for_fields = Lock()      # derivatives are computed by several threads, and all of them may need new fields

    def cut_couplings(self, number):
        """(number of the site inside, label, the two qubits) for a window. Couplings with the same label act on the window with the same field."""
        for site, index in number.items():
            for qubits, kind, other in self.couplings.get(site, ()):
                if other not in number:
                    key = kind, self.symmetric[kind] or qubits[0] == site, self.surroundings.class_of[other]
                    if key not in self.labels:
                        self.labels[key] = self.label_of_a_field(kind, self.gates_of_a_field(qubits, qubits[0] == site, other))
                    if self.labels[key] is not None:
                        yield index, self.labels[key], qubits

    def label_of_a_field(self, kind, found):
        """The same number for the same field, and None if there is no field, which happens by symmetry."""
        angles = found[1] * found[2][:, None, None]
        field = np.round(angles - np.trace(angles, axis1=1, axis2=2)[:, None, None] * np.eye(2) / 2, DIGITS) + 0.0                # no -0.0
        if not field.any():
            return None
        label = self.kinds.setdefault((kind, field.tobytes()), len(self.kinds))
        self.examples.setdefault(label, found)
        return label

    def prepare(self, regions):
        """Finds the density matrices around these regions, all together."""
        around = {other for region in regions if region not in self.posed for site in sites_of(region) for _, _, other in self.couplings.get(site, ())
                  if not region >> other & 1}
        self.surroundings.prepare(around)

    def pose(self, region):
        if region not in self.posed:
            self.prepare([region])
        return super().pose(region)

    def labels_of_the_edge(self, number):
        labels = {}
        for index, label, _ in self.cut_couplings(number):
            labels.setdefault(index, []).append(label)
        return {index: tuple(sorted(found)) for index, found in labels.items()}

    def parts(self, size):
        self.prepare([region for support in self.strings for region in self.families.weights(support, size)])
        return super().parts(size)

    def add_fields(self, numbers):
        """The gates for the cut couplings of these windows. A field is known only when its matrices are in the table."""
        labels = {label for number in numbers for _, label, _ in self.cut_couplings(number)}
        with self.lock_for_fields:
            matrices, fields, first = [], {}, len(self.table.matrices)
            for label in sorted(labels - self.fields.keys()):
                found, hamiltonians, durations = self.examples[label]
                fields[label] = np.arange(first, first + len(found)), [
                    Gate(matrix, (0,), generator=Generator(hamiltonian, duration, is_a_field=True))
                    for matrix, hamiltonian, duration in zip(found, hamiltonians, durations)]
                matrices.append(found)
                first += len(found)
            if matrices:
                new = np.zeros((sum(map(len, matrices)), 4, 4), dtype=complex)
                new[:, :2, :2] = np.concatenate(matrices)
                self.table.conserving = np.concatenate([self.table.conserving, conserve_ones(new)])
                self.table.matrices = np.concatenate([self.table.matrices, new])
                self.fields.update(fields)

    def gates_of_a_field(self, qubits, first_is_inside, outside):
        """The matrices, the Hamiltonians and the durations for all gates of a coupling."""
        gates = [self.expectation.evolution.gates[index] for index in self.gates_on[qubits]]
        hamiltonians = np.array([gate.generator.hamiltonian for gate in gates]).reshape(-1, 2, 2, 2, 2)
        density, durations = self.surroundings.during(outside, [gate.time for gate in gates]), np.array([gate.generator.duration for gate in gates])
        averaged = np.einsum("gijkl,glj->gik" if first_is_inside else "gijkl,gki->gjl", hamiltonians, density)
        energies, states = np.linalg.eigh(averaged)
        return np.einsum("gij,gj,gkj->gik", states, np.exp(-1j * durations[:, None] * energies), states.conj()), averaged, durations

    def window_table(self, number):
        inside, cut = self.gates_of(number), list(self.cut_couplings(number))
        window = self.table.window(inside, number)
        if not cut:
            return window
        gates = [self.gates_on[qubits] for _, _, qubits in cut]
        order = np.argsort(np.concatenate([inside, *gates]), kind="stable")
        sites = np.repeat([index for index, _, _ in cut], [len(indices) for indices in gates])
        window.matrix_of = np.concatenate([window.matrix_of, *(self.fields[label][0] for _, label, _ in cut)])[order]
        window.qubits = np.concatenate([window.qubits, np.stack([sites, sites], axis=1)])[order]
        window.times = np.concatenate([window.times, *(self.table.times[indices] for indices in gates)])[order]
        return window

    def expectation_values(self, problems, times):
        problems = list(problems)
        self.add_fields([number for number, _ in problems])
        return super().expectation_values(problems, times)

    def problem(self, number, observable):
        self.add_fields([number])
        gates, states = self.expectation.evolution.gates, self.expectation.initial_state.single_qubit_states
        found = [(index, gates[index].relabelled(number)) for index in self.gates_of(number)]
        for site, label, qubits in self.cut_couplings(number):
            found += [(index, gate.changed(qubits=(site,), time=gates[index].time))
                      for index, gate in zip(self.gates_on[qubits], self.fields[label][1])]
        evolution = Evolution([gate for _, gate in sorted(found, key=lambda item: item[0])], self.expectation.evolution.duration)
        return type(self.expectation)(observable, ProductState([states[site] for site in number]), evolution)


class Surroundings:
    """The density matrices of single qubits, for the initial state and for the end of every time step."""

    def __init__(self, windows, rounds):
        self.windows, self.times = windows, np.unique(windows.table.times)
        self.round_before = EmbeddedWindows(windows, self.times, rounds - 1) if rounds else None
        self.class_of, self.densities, self.classes = {}, [], {}        # the qubits of a class have the same density matrices

    def during(self, site, ends):
        """The averages over the time steps that end at these times."""
        density, last = self.densities[self.class_of[site]], np.searchsorted(self.times, ends) + 1
        return (density[last - 1] + density[last]) / 2

    def prepare(self, sites):
        missing = [site for site in sorted(sites) if site not in self.class_of]
        states = self.windows.expectation.initial_state.single_qubit_states
        if self.round_before is None:
            for site in missing:
                self.remember(site, states[site].tobytes(), lambda site=site: np.array([density_of(states[site])] * (len(self.times) + 1)))
            return
        around = {site: list(self.windows.families.graph.growing_windows(1 << site, SITES_AROUND_A_QUBIT))[-1] for site in missing}
        self.round_before.prepare(around.values())
        places, wanted = {}, {}
        for site, region in around.items():
            number, key = self.round_before.pose(region)
            places[site] = key, number[site]
            if places[site] not in self.classes:
                wanted.setdefault(places[site], (site, number))
        problems = [(number, [((number[site], letter),) for letter in "XYZ"]) for site, number in wanted.values()]
        solved = dict(zip(wanted, self.round_before.expectation_values(problems, self.times)))
        for site, place in places.items():
            self.remember(site, place, lambda place=place, site=site: self.over_time(states[site], solved[place]))

    def remember(self, site, name, densities):
        if name not in self.classes:
            self.classes[name] = len(self.densities)
            self.densities.append(densities())
        self.class_of[site] = self.classes[name]

    def over_time(self, state, polarizations):
        x, y, z = polarizations.T
        if self.windows.conserving:
            x, y = np.zeros_like(x), np.zeros_like(y)                    # up to rounding errors, which would hide the conservation
        after = np.array([[1 + z, x - 1j * y], [x + 1j * y, 1 - z]]).transpose(2, 0, 1) / 2
        return np.concatenate([[density_of(state)], after])


def density_of(state):
    return np.outer(state, np.conj(state))
