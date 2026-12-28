"""Random problems for PathTube, each compared with an answer that does not come from PathTube (see reference.py).

    python random_problems.py                                 40 problems of every kind on 4 processes
    python random_problems.py 60 1000 results.jsonl           1000 of every kind on 60 processes; the comparisons are written to a file
    python random_problems.py 60 1000 results.jsonl 5000      the same with other random numbers, from the seed 5000 on"""
import json
import os
import sys
import time
import warnings
import zlib
from multiprocessing import Pool

if __name__ == "__main__":
    os.environ.update(PATHTUBE_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np

import pathtube as pt
import reference as ref

LATTICES = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (2, 2), (2, 3), (3, 2), (2, 4), (3, 3), (4, 2), (2, 5)]


# ---- the same data for both programs ------------------------------------------------------------------------------------------------

def pick(g, options):
    return options[int(g.integers(len(options)))]


def to_operator(qubits, terms):
    family, total = {"X": qubits.pauli_x, "Y": qubits.pauli_y, "Z": qubits.pauli_z}, 0
    for coefficient, string in terms:
        part = coefficient
        for qubit, letter in string.items():
            part = part * family[letter][qubit]
        total = total + part
    return total


def random_strings(g, n, number, heaviest):
    return [(float(g.normal()), {int(q): pick(g, "XYZ") for q in g.choice(n, int(g.integers(1, min(n, heaviest) + 1)), replace=False)})
            for _ in range(number)]


def random_observable(g, n):
    identity = [(float(g.normal()), {})] if g.random() < 0.3 else []
    return random_strings(g, n, int(g.integers(1, 4)), pick(g, [1, 2, n])) + identity


def random_state(g, n):
    kind = g.random()
    if kind < 0.2:
        return [[1, 0]] * n
    if kind < 0.6:
        return [[0, 1] if g.random() < 0.5 else [1, 0] for _ in range(n)]
    return (g.normal(size=(n, 2)) + 1j * g.normal(size=(n, 2))).tolist()


def random_unitary(g, dimension):
    q, r = np.linalg.qr(g.normal(size=(dimension, dimension)) + 1j * g.normal(size=(dimension, dimension)))
    return q * (np.diag(r) / abs(np.diag(r)))


def exponential(number_of_qubits, *terms):
    """exp(-i sum of the terms)"""
    return ref.evolution_operator(terms, number_of_qubits, 1.0)


def random_gate(g, n, share_of_pairs=0.6):
    """(the gate of PathTube, its matrix from the definition, its qubits)"""
    if n > 1 and g.random() < share_of_pairs:
        a, b = (int(q) for q in g.choice(n, 2, replace=False))
        u, v, eighth, X, Z, XX, YY, ZZ = *g.uniform(-np.pi, np.pi, 2), np.pi / 4, {1: "X"}, {0: "Z"}, *({0: p, 1: p} for p in "XYZ")
        kind = int(g.integers(5))
        if kind == 0:           # exp(-i pi/4 (1 - Z)(1 - X))
            return pt.gates.controlled_not(a, b), exponential(2, (eighth, {}), (-eighth, Z), (-eighth, X), (eighth, {**Z, **X})), [a, b]
        if kind == 1:           # exp(-i pi/4 (1 - Z)(1 - Z))
            return pt.gates.controlled_z(a, b), exponential(2, (eighth, {}), (-eighth, Z), (-eighth, {1: "Z"}), (eighth, ZZ)), [a, b]
        if kind == 2:
            return pt.gates.iswap(a, b), exponential(2, (-eighth, XX), (-eighth, YY)), [a, b]
        if kind == 3:
            phase = exponential(2, (v / 4, {}), (-v / 4, Z), (-v / 4, {1: "Z"}), (v / 4, ZZ))
            return pt.gates.fermionic_simulation(a, b, u, v), exponential(2, (u / 2, XX), (u / 2, YY)) @ phase, [a, b]
        matrix = random_unitary(g, 4)
        return pt.gates.unitary(matrix, a, b), matrix, [a, b]
    qubit, angle, letter, kind = int(g.integers(n)), float(g.uniform(-np.pi, np.pi)), pick(g, "XYZ"), int(g.integers(5))
    if kind == 0:               # half a turn about the axis between X and Z
        return pt.gates.hadamard(qubit), 1j * exponential(1, (np.pi / 8 ** 0.5, {0: "X"}), (np.pi / 8 ** 0.5, {0: "Z"})), [qubit]
    if kind == 1:
        return getattr(pt.gates, "pauli_" + letter.lower())(qubit), ref.PAULI[letter], [qubit]
    if kind in (2, 3):
        return getattr(pt.gates, "rotation_" + letter.lower())(qubit, angle), exponential(1, (angle / 2, {0: letter})), [qubit]
    matrix = random_unitary(g, 2)
    return pt.gates.unitary(matrix, qubit), matrix, [qubit]


def random_circuit(g, n, number_of_gates, share_of_pairs=0.6):
    made = [random_gate(g, n, share_of_pairs) for _ in range(number_of_gates)]
    return pt.Circuit([gate for gate, _, _ in made]), [(matrix, qubits) for _, matrix, qubits in made]


def run(gates, psi):
    for matrix, qubits in gates:
        psi = ref.act(matrix, qubits, psi)
    return psi


def inverse(gates):
    return [(matrix.conj().T, qubits) for matrix, qubits in reversed(gates)]


def square_lattice(rows, columns):
    """The lattice, and its bonds from the reference."""
    lattice, bonds = pt.SquareLattice(rows, columns), ref.neighbours(rows, columns)
    assert len(lattice.bonds) == len(bonds) and {frozenset(bond) for bond in lattice.bonds} == {frozenset(bond) for bond in bonds}
    return lattice, bonds


def random_model(g, largest=9, on_a_lattice=False):
    """The number of qubits, the lattice or None, and the terms of a Hamiltonian, with all kinds of couplings between two qubits."""
    if on_a_lattice or g.random() < 0.75:
        lattice, pairs = square_lattice(*pick(g, [shape for shape in LATTICES if shape[0] * shape[1] <= largest]))
        n = len(lattice)
    else:
        lattice, n = None, int(g.integers(2, largest + 1))
        pairs = [(a, b) for a in range(n) for b in range(a)]
        pairs = [pairs[k] for k in g.choice(len(pairs), min(len(pairs), int(g.integers(1, 2 * n))), replace=False)]
    strength, kind, uniform, terms = float(g.uniform(0.2, 1.2)), int(g.integers(5)), g.random() < 0.6, []
    for a, b in pairs:
        J = strength if uniform else float(strength * g.uniform(-1, 1))
        terms += [[(J, {a: "Z", b: "Z"})],
                  [(J, {a: "X", b: "X"}), (J, {a: "Y", b: "Y"}), (0.7 * J, {a: "Z", b: "Z"})],
                  [(J, {a: p, b: p}) for p in "XYZ"],
                  [(J, {a: pick(g, "XYZ"), b: pick(g, "XYZ")})],
                  [(J * float(g.uniform(-1, 1)), {a: p, b: q}) for p in "XYZ" for q in "XYZ" if g.random() < 0.4]][kind]
    terms += [(0.8 if uniform else float(g.uniform(-1, 1)), {q: p}) for p in pick(g, ["X", "XZ", "XYZ", ""]) for q in range(n)]
    return n, lattice, terms or [(1.0, {0: "X"})]


def compared(result, exact, target=None, **more):
    return dict(value=float(result.value), error=float(result.estimated_error), exact=float(exact), target=target,
                converged=bool(target and result.converged), method=type(result).__name__, **more)


# ---- the kinds of problems ----------------------------------------------------------------------------------------------------------

def operators(g):
    """Sums, products, adjoints, and matrices of operators."""
    n = int(g.integers(1, 6))
    qubits, every, x = pt.Qubits(n), list(range(n)), float(g.normal())
    terms = [random_strings(g, n, int(g.integers(1, 5)), n) for _ in range(3)]
    (a, b, c), (A, B, C) = [to_operator(qubits, t) for t in terms], [ref.dense(t, n) for t in terms]
    ours = (a * b + x * c - b * a / 2) * (1j * c) - 0.5
    exact = (A @ B + x * C - B @ A / 2) @ (1j * C) - 0.5 * np.eye(2 ** n)
    difference = max(abs(ours.matrix(every) - exact).max(), abs(ours.adjoint().matrix(every) - exact.conj().T).max())
    yield dict(value=float(difference), error=0.0, exact=0.0)
    yield dict(value=float(ours.is_hermitian()), error=0.0, exact=float(abs(exact - exact.conj().T).max() < 1e-12))


def circuits(g):
    """All gates, with methods that keep everything and have to give the exact value."""
    n = int(g.integers(1, 10))
    qubits, state, observable = pt.Qubits(n), random_state(g, n), random_observable(g, n)
    circuit, gates = random_circuit(g, n, int(g.integers(1, 80)))
    if g.random() < 0.2:
        circuit, gates = circuit.adjoint(), inverse(gates)
    exact = ref.mean(observable, run(gates, ref.product_state(state)))
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), circuit)
    yield compared(problem.compute(), exact)
    yield compared(problem.compute(method="path_tube", max_configurations=4096), exact)
    if n > 1:
        yield compared(problem.compute(method="averaging", kept_worldlines=n), exact)


def evolutions(g):
    """Constant Hamiltonians on lattices and on arbitrary graphs."""
    n, lattice, hamiltonian = random_model(g)
    qubits, state, observable = pt.Qubits(lattice or n), random_state(g, n), random_observable(g, n)
    duration, target = float(g.uniform(0.1, 2.0)) * pick(g, [1] * 9 + [-1]), pick(g, [0.03, 0.01, 1e-3, 1e-4])
    exact = ref.mean(observable, ref.act(ref.evolution_operator(hamiltonian, n, duration), list(range(n)), ref.product_state(state)))
    evolution = pt.time_evolution(to_operator(qubits, hamiltonian), duration, order=pick(g, [2, 2, 4]))
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    for method in ("auto", pick(g, ["path_tube", "state_vector"] + ["linked_clusters"] * (lattice is not None))):
        yield compared(problem.compute(target_error=target, method=method), exact, target)


def pulses(g):
    """Hamiltonians that change in time: ramps, oscillations, and jumps."""
    n, lattice, hamiltonian = random_model(g, 7)
    qubits, state, observable = pt.Qubits(lattice or n), random_state(g, n), random_observable(g, n)
    duration, target, frequency = float(g.uniform(0.3, 1.5)), pick(g, [0.03, 0.01, 1e-3]), float(g.uniform(1, 8))
    slope, after, jump = float(g.uniform(-1, 1)), float(g.uniform(-1, 1)), float(g.uniform(0.1, 0.9)) * duration
    # The second argument is a time inside the current piece: it decides on which side of the jump the piece lies.
    shapes = [lambda t, _: 1.0, lambda t, _: 1 + slope * t, lambda t, _: np.cos(frequency * t), lambda _, inside: 1.0 if inside < jump else after]
    kinds = g.integers(4, size=len(hamiltonian))
    groups = [[term for term, kind in zip(hamiltonian, kinds) if kind == k] for k in range(4)]
    final = ref.evolve_in_time([ref.dense(group, n) for group in groups], shapes, [jump], duration, ref.product_state(state))
    parts = [to_operator(qubits, group) for group in groups]
    evolution = pt.time_evolution(lambda t: sum(shape(t, t) * part for shape, part, group in zip(shapes, parts, groups) if group), duration,
                                  time_step=float(g.uniform(0.02, 0.1)))
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    yield compared(problem.compute(target_error=target), ref.mean(observable, final), target)


def echoes(g):
    """Out-of-time-order correlators <(B(t) M)^(2 order)>, computed from this definition."""
    order, of_a_circuit, target = pick(g, [1, 1, 2, 3]), g.random() < 0.5, None
    if of_a_circuit:
        n = int(g.integers(2, 9))
        qubits = pt.Qubits(n)
        forward, gates = random_circuit(g, n, int(g.integers(1, 60)))
    else:
        n, lattice, hamiltonian = random_model(g, 8)
        qubits, duration, target = pt.Qubits(lattice or n), float(g.uniform(0.1, 1.5)), pick(g, [0.03, 0.01, 1e-3])
        forward = pt.time_evolution(to_operator(qubits, hamiltonian), duration)
        gates = [(ref.evolution_operator(hamiltonian, n, duration), list(range(n)))]
    butterfly, measured = ([(1.0, random_strings(g, n, 1, 3)[0][1])] for _ in range(2))
    state, signs = random_state(g, n), g.choice([-1, 1], len(measured[0][1]))
    signs[-1] *= np.prod(signs)                              # an eigenstate of the measured operator with eigenvalue 1
    for (qubit, letter), sign in zip(measured[0][1].items(), signs.tolist()):
        state[qubit] = {"X": [1, sign], "Y": [1, 1j * sign], "Z": [1, 0] if sign > 0 else [0, 1]}[letter]
    start = psi = ref.product_state(state)
    for _ in range(2 * order):
        psi = run(inverse(gates), ref.act_operator(butterfly, run(gates, ref.act_operator(measured, psi))))
    problem = pt.otoc(forward, to_operator(qubits, butterfly), to_operator(qubits, measured), qubits.product_state(state), order=order)
    exact = np.vdot(start, psi).real
    yield compared(problem.compute(target_error=target), exact, target)
    if of_a_circuit:
        yield compared(problem.compute(method="averaging", kept_worldlines=n), exact)


def derivatives(g):
    """The derivative with respect to the strength of a term, against a difference of exact values."""
    n, lattice, hamiltonian = random_model(g, 8, on_a_lattice=True)
    qubits, state, observable = pt.Qubits(lattice), random_state(g, n), random_observable(g, n)
    duration, h, start = float(g.uniform(0.2, 1.5)), 2e-4, ref.product_state(state)
    term = {qubit: pick(g, "XYZ") if g.random() < 0.3 else letter for qubit, letter in pick(g, hamiltonian)[1].items()}

    def value(strength):
        return ref.mean(observable, ref.act(ref.evolution_operator(hamiltonian + [(strength, term)], n, duration), list(range(n)), start))

    exact = (8 * (value(h) - value(-h)) - (value(2 * h) - value(-2 * h))) / (12 * h)
    evolution = pt.time_evolution(to_operator(qubits, hamiltonian), duration, time_step=0.04, order=4)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    for method, options in (("state_vector", {}), ("linked_clusters", {}), ("path_tube", dict(max_configurations=2 ** int(g.integers(4, 9))))):
        found = problem.compute(method=method, **options).derivative(to_operator(qubits, [(1.0, term)]))
        # the estimated error of a derivative does not contain the time step
        yield dict(value=float(found.value), error=float(found.estimated_error), exact=float(exact), allowed=1e-5, method=method, **options)


def two_hamiltonians(g):
    """One Hamiltonian after another, sometimes backwards, with the time step given and with (row, column) as the names of the sites."""
    n, lattice, first = random_model(g, 8, on_a_lattice=True)
    qubits, bonds, columns = pt.Qubits(lattice), ref.neighbours(lattice.rows, lattice.columns), lattice.columns
    second = [(float(g.uniform(-1, 1)), {a: p, b: p}) for a, b in bonds for p in "XYZ"] + [(float(g.normal()), {int(g.integers(n)): "X"})]
    durations, site, target = g.uniform(0.1, 0.8, 2).tolist(), int(g.integers(n)), pick(g, [0.03, 0.01, 1e-3])
    one, two = (pt.time_evolution(to_operator(qubits, terms), duration, time_step=pick(g, [0.02, 0.05, 0.1]), order=pick(g, [2, 4]))
                for terms, duration in zip((first, second), durations))
    backwards, letter, state = g.random() < 0.5, pick(g, "XYZ"), [[0, 1] if sum(divmod(q, columns)) % 2 else [1, 0] for q in range(n)]
    observable = {"X": qubits.pauli_x, "Y": qubits.pauli_y, "Z": qubits.pauli_z}[letter][divmod(site, columns)]
    problem = pt.expectation(observable, qubits.neel_state(), one.then(two.adjoint() if backwards else two))
    psi = ref.act(ref.evolution_operator(first, n, durations[0]), list(range(n)), ref.product_state(state))
    psi = ref.act(ref.evolution_operator(second, n, -durations[1] if backwards else durations[1]), list(range(n)), psi)
    yield compared(problem.compute(target_error=target, method=pick(g, ["auto", "path_tube"])), ref.mean([(1.0, {site: letter})], psi), target)


def time_series(g):
    """The value at every time step."""
    n, lattice, hamiltonian = random_model(g, 8)
    qubits, state, observable = pt.Qubits(lattice or n), random_state(g, n), random_observable(g, n)
    duration, target = float(g.uniform(0.3, 2.0)), pick(g, [0.03, 0.01, 1e-3])
    evolution = pt.time_evolution(to_operator(qubits, hamiltonian), duration)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    series = problem.time_series(target_error=target, method=pick(g, ["auto", "path_tube"] + ["linked_clusters"] * (lattice is not None)))
    yield dict(value=float(series.times[-1]), error=0.0, exact=duration)
    for time, value, error, converged in zip(series.times, series.values, series.estimated_errors, series.converged):
        psi = ref.act(ref.evolution_operator(hamiltonian, n, float(time)), list(range(n)), ref.product_state(state))
        yield dict(value=float(value), error=float(error), exact=ref.mean(observable, psi), target=target, converged=bool(converged))


def few_configurations(g):
    """A path tube with too few configurations: is its error estimated correctly?"""
    if g.random() < 0.4:
        n = int(g.integers(8, 11))
        qubits = pt.Qubits(n)
        evolution, gates = random_circuit(g, n, int(g.integers(5, 40)), 0.4)
    else:
        n, lattice, hamiltonian = random_model(g, 10)
        qubits, duration = pt.Qubits(lattice or n), float(g.uniform(0.2, 1.5))
        evolution = pt.time_evolution(to_operator(qubits, hamiltonian), duration)
        gates = [(ref.evolution_operator(hamiltonian, n, duration), list(range(n)))]
    state, observable = random_state(g, n), random_observable(g, n)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    yield compared(problem.compute(method="path_tube", max_configurations=2 ** int(g.integers(6, 10))),
                   ref.mean(observable, run(gates, ref.product_state(state))))


def few_worldlines(g):
    """The averaging engine with some of the worldlines."""
    n = int(g.integers(6, 11))
    qubits, state, observable = pt.Qubits(n), random_state(g, n), random_strings(g, n, 1, 2)
    evolution, gates = random_circuit(g, n, int(g.integers(5, 60)))
    if g.random() < 0.5:
        qubit, letter = int(g.integers(n)), pick(g, "XYZ")
        evolution = evolution.then(to_operator(qubits, [(1.0, {qubit: letter})])).then(evolution.adjoint())
        gates = gates + [(ref.PAULI[letter], [qubit])] + inverse(gates)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    try:
        result = problem.compute(method="averaging", kept_worldlines=int(g.integers(2, n)))
    except ValueError as error:                              # the message says how many worldlines are needed
        assert "worldlines" in str(error)
        return
    yield compared(result, ref.mean(observable, run(gates, ref.product_state(state))))


def spins_from_fermions(C, i, j):
    """<Z_i Z_j> for j > i, and <Z_i> for j = i, from the correlations of the fermions."""
    value = 1 - 2 * C[i, i].real
    return value if i == j else value - 2 * C[j, j].real + 4 * (C[i, i] * C[j, j] - abs(C[i, j]) ** 2).real


def derivatives_on_chains(g):
    """Hopping chains of 13 to 24 sites, with too few configurations for the state: is the error of the derivative estimated correctly?"""
    n, duration = int(g.integers(13, 21)), float(g.uniform(0.3, 1.0))
    couplings, fields, bits = g.uniform(0.3, 0.8, n - 1), g.normal(size=n) * pick(g, [0.1, 0.5]), g.integers(2, size=n).tolist()
    i, h = int(g.integers(3, n - 6)), 1e-3
    j, bond, of_a_field = i + int(g.integers(3)), i + int(g.integers(-2, 3)), g.random() < 0.3

    def value(strength):
        change = strength * (np.arange(n) == bond)
        return spins_from_fermions(ref.hopping_chain(couplings + (not of_a_field) * change[:-1], fields + of_a_field * change, bits, duration), i, j)

    hamiltonian = [(float(J), {a: p, a + 1: p}) for a, J in enumerate(couplings) for p in "XY"] + [(float(f), {a: "Z"}) for a, f in enumerate(fields)]
    qubits = pt.Qubits(pt.Chain(n))
    evolution = pt.time_evolution(to_operator(qubits, hamiltonian), duration, time_step=0.1, order=4)
    problem = pt.expectation(to_operator(qubits, [(1.0, {i: "Z", j: "Z"})]), qubits.computational_basis_state(bits), evolution)
    found = problem.compute(method="path_tube", max_configurations=2 ** int(g.integers(4, 9))).derivative(
        to_operator(qubits, [(1.0, {bond: "Z"})] if of_a_field else [(1.0, {bond: p, bond + 1: p}) for p in "XY"]))
    yield dict(value=float(found.value), error=float(found.estimated_error), allowed=1e-5,
               exact=float((8 * (value(h) - value(-h)) - (value(2 * h) - value(-2 * h))) / (12 * h)))


def free_fermions(g):
    """Hopping chains of 16 to 60 sites."""
    n, duration, target = int(g.integers(16, 61)), float(g.uniform(0.2, 1.4)), pick(g, [0.03, 0.01, 1e-3])
    couplings = float(g.uniform(0.2, 0.8)) * (np.ones(n - 1) if g.random() < 0.5 else g.uniform(0.3, 1.3, n - 1))
    fields, bits = g.normal(size=n) * pick(g, [0, 1]), [site % 2 for site in range(n)] if g.random() < 0.4 else g.integers(2, size=n).tolist()
    C = ref.hopping_chain(couplings, fields, bits, duration)
    i = int(g.integers(n - 3))
    j = i + int(g.integers(4))
    exact = spins_from_fermions(C, i, j)
    hamiltonian = [(float(J), {a: p, a + 1: p}) for a, J in enumerate(couplings) for p in "XY"]
    hamiltonian += [(float(h), {a: "Z"}) for a, h in enumerate(fields) if h]
    qubits = pt.Qubits(pt.Chain(n))
    problem = pt.expectation(to_operator(qubits, [(1.0, {i: "Z", j: "Z"})]), qubits.computational_basis_state(bits),
                             pt.time_evolution(to_operator(qubits, hamiltonian), duration))
    yield compared(problem.compute(target_error=target, memory_limit="1GB", largest_window=16), exact, target)


def flipped_spins(g):
    """One or two flipped spins on square lattices of 16 to 49 sites."""
    lattice, bonds = square_lattice(*pick(g, [(4, 4), (4, 5), (5, 5), (5, 6), (6, 6), (7, 7)]))
    n, bits = len(lattice), [0] * len(lattice)
    for site in g.choice(n, 1 if n > 36 else int(g.integers(1, 3)), replace=False):
        bits[site] = 1
    J, D, duration, target = float(g.uniform(0.1, 0.6)), float(g.uniform(-1, 1)), float(g.uniform(0.3, 2.0)), pick(g, [0.03, 0.01, 1e-3])
    sites = pick(g, [bond for bond in bonds if bits.index(1) in bond])[:int(g.integers(1, 3))]
    hamiltonian = [(c, {a: p, b: p}) for a, b in bonds for c, p in ((J, "X"), (J, "Y"), (D, "Z"))]
    qubits = pt.Qubits(lattice)
    problem = pt.expectation(to_operator(qubits, [(1.0, {site: "Z" for site in sites})]), qubits.computational_basis_state(bits),
                             pt.time_evolution(to_operator(qubits, hamiltonian), duration))
    yield compared(problem.compute(target_error=target, memory_limit="1GB", largest_window=16),
                   ref.few_flips(n, bonds, J, D, bits, duration, sites), target)


def clifford_circuits(g):
    """Clifford circuits on 20 to 60 qubits."""
    n, gates = int(g.integers(20, 61)), []
    matrices = [np.array([[1, 1], [1, -1]]) / 2 ** 0.5, np.diag([1, 1j]), np.eye(4)[[0, 1, 3, 2]], np.diag([1.0, 1, 1, -1]),
                np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])]
    for _ in range(int(g.integers(n, 6 * n))):
        first, matrix = int(g.integers(n)), pick(g, matrices)
        gates.append((matrix, [first, (first + pick(g, [1, 1, 1, 5])) % n][:len(matrix) // 2]))
    qubits, state, string = pt.Qubits(n), random_state(g, n), random_strings(g, n, 1, 3)[0][1]
    circuit = pt.Circuit([pt.gates.unitary(matrix, *places) for matrix, places in gates])
    problem = pt.expectation(to_operator(qubits, [(1.0, string)]), qubits.product_state(state), circuit)
    yield compared(problem.compute(target_error=0.01, memory_limit="1GB"), ref.clifford_value(gates, string, state), 0.01)


KINDS = {kind.__name__: kind for kind in (operators, circuits, evolutions, pulses, echoes, two_hamiltonians, derivatives,
                                          derivatives_on_chains, time_series, few_configurations,
                                          few_worldlines, free_fermions, flipped_spins, clifford_circuits)}


def solve(job):
    """All comparisons for one problem."""
    kind, seed = job
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = list(KINDS[kind](np.random.default_rng([zlib.crc32(kind.encode()), seed])))
    return [dict(kind=kind, seed=seed, **row) for row in rows]


def judge(rows):
    """(comparisons with a true error above the estimate, converged results with a true error above the target)"""
    def within(row, error):                  # not true for a value that is not a number
        return abs(row["value"] - row["exact"]) <= error

    outside = [row for row in rows if not within(row, row["error"] + row.get("allowed", 1e-6 if row["error"] else 1e-9))]
    return outside, [row for row in rows if row.get("converged") and not within(row, row["target"])]


if __name__ == "__main__":
    processes, number = (int(word) for word in (sys.argv[1:3] + ["4", "40"][len(sys.argv[1:3]):]))
    first, begin, solved = int(sys.argv[4]) if len(sys.argv) > 4 else 0, time.time(), {kind: [] for kind in KINDS}
    with Pool(processes, maxtasksperchild=50) as pool:
        for rows in pool.imap_unordered(solve, [(kind, seed) for seed in range(first, first + number) for kind in KINDS]):
            for row in rows:
                solved[row["kind"]].append(row)
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as file:
            file.writelines(json.dumps(row) + "\n" for rows in solved.values() for row in rows)
    print(f"{number} problems of every kind in {time.time() - begin:.0f} s")
    print(f"{'':20s}{'comparisons':>12s}{'error above the estimate':>26s}{'converged':>11s}{'of these, above the target':>28s}")
    for kind, rows in solved.items():
        outside, wrong = judge(rows)
        print(f"{kind:20s}{len(rows):12d}{len(outside):18d} ({len(outside) / max(1, len(rows)):.1%}){sum(bool(r.get('converged')) for r in rows):11d}"
              f"{len(wrong):28d}")
