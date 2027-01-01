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
from problem_data import (compared, pick, random_circuit, random_couplings, random_graph, random_model, random_observable, random_state,
                          random_strings, run, to_operator)
from problems_on_large_systems import (clifford_circuits, couplings_at_all_distances, derivatives_on_chains, flipped_spins, free_fermions,
                                       long_products, still_neighbours)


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
        circuit, gates = circuit.adjoint(), ref.inverse(gates)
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
    for method in ("auto", pick(g, ["path_tube", "state_vector", "linked_clusters"])):
        yield compared(problem.compute(target_error=target, method=method), exact, target)


def graphs(g):
    """Time evolutions on graphs of 10 to 15 qubits, from windows that hold only a part of them."""
    n, pairs = random_graph(g, 10, 15)
    hamiltonian, state, target = random_couplings(g, n, pairs), random_state(g, n), pick(g, [0.03, 0.01, 1e-3])
    duration, first = float(g.uniform(0.1, 1.2)), pairs[int(g.integers(len(pairs)))]
    observable = pick(g, [[(1.0, {first[0]: pick(g, "XYZ")})], [(1.0, {q: pick(g, "XYZ") for q in first})],
                          [(1 / n, {q: "Z"}) for q in range(n)], random_strings(g, n, 2, 2)])
    exact = ref.mean(observable, ref.evolve(hamiltonian, duration, ref.product_state(state)))
    qubits = pt.Qubits(n)
    evolution = pt.time_evolution(to_operator(qubits, hamiltonian), duration)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    largest = int(g.integers(7, n))
    try:
        result = problem.compute(target_error=target, method="linked_clusters", largest_window=largest)
        yield compared(result, exact, target, sites=n, largest=largest)
    except ValueError as error:                                          # two qubits that are far apart fit into no window
        assert "no window" in str(error)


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
        psi = run(ref.inverse(gates), ref.act_operator(butterfly, run(gates, ref.act_operator(measured, psi))))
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
        # the exact derivative is a difference quotient, which is not exact either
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
    series = problem.time_series(target_error=target, method=pick(g, ["auto", "path_tube", "linked_clusters"]))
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
        gates = gates + [(ref.PAULI[letter], [qubit])] + ref.inverse(gates)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state), evolution)
    try:
        result = problem.compute(method="averaging", kept_worldlines=int(g.integers(2, n)))
    except ValueError as error:                              # the message says how many worldlines are needed
        assert "worldlines" in str(error)
        return
    yield compared(result, ref.mean(observable, run(gates, ref.product_state(state))))


KINDS = {kind.__name__: kind for kind in (operators, circuits, evolutions, graphs, pulses, echoes, two_hamiltonians, derivatives,
                                          derivatives_on_chains, time_series, few_configurations,
                                          few_worldlines, free_fermions, flipped_spins, couplings_at_all_distances,
                                          clifford_circuits, still_neighbours, long_products)}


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
