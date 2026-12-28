"""Random problems on systems that are too large for a complete state, but that have an exact solution (see random_problems.py)."""
from itertools import combinations

import numpy as np

import pathtube as pt
import reference as ref
from problem_data import compared, pick, random_couplings, random_state, random_strings, square_lattice, to_operator


def derivatives_on_chains(g):
    """Hopping chains of 13 to 24 sites, with too few configurations for the state: is the error of the derivative estimated correctly?"""
    n, duration = int(g.integers(13, 21)), float(g.uniform(0.3, 1.0))
    couplings, fields, bits = g.uniform(0.3, 0.8, n - 1), g.normal(size=n) * pick(g, [0.1, 0.5]), g.integers(2, size=n).tolist()
    i, h = int(g.integers(3, n - 6)), 1e-3
    j, bond, of_a_field = i + int(g.integers(3)), i + int(g.integers(-2, 3)), g.random() < 0.3

    def value(strength):
        change = strength * (np.arange(n) == bond)
        chain = ref.hopping_chain(couplings + (not of_a_field) * change[:-1], fields + of_a_field * change, bits, duration)
        return ref.spins_from_fermions(chain, i, j)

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
    exact = ref.spins_from_fermions(C, i, j)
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


def couplings_at_all_distances(g):
    """Ising couplings that fall off with a power of the distance, on chains and square lattices of 16 to 60 sites."""
    lattice = pt.Chain(int(g.integers(16, 61))) if g.random() < 0.6 else pt.SquareLattice(*[int(g.integers(4, 8))] * 2)
    n, power, target = len(lattice), pick(g, [0.5, 1, 1.5, 2, 3, 6]), pick(g, [0.03, 0.01, 0.003])
    points, site = np.array(lattice.coordinates), int(g.integers(n))
    state = [[1, 1]] * n if g.random() < 0.5 else (g.normal(size=(n, 2)) + 1j * g.normal(size=(n, 2))).tolist()
    distances = np.linalg.norm(points[:, None] - points[None], axis=2) + np.eye(n)
    couplings = float(g.uniform(0.2, 1)) / distances ** power * (1 + pick(g, [0, 0.5]) * g.normal(size=(n, n)))
    couplings, duration, qubits = np.triu(couplings, 1) + np.triu(couplings, 1).T, float(g.uniform(0.1, 1)), pt.Qubits(lattice)
    hamiltonian = [(float(couplings[pair]), {pair[0]: "Z", pair[1]: "Z"}) for pair in combinations(range(n), 2)]
    problem = pt.expectation(qubits.pauli_x[site], qubits.product_state(state), pt.time_evolution(to_operator(qubits, hamiltonian), duration))
    yield compared(problem.compute(target_error=target, largest_window=13, method="linked_clusters"),
                   ref.ising_without_fields(couplings, duration, state, site), target)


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


def still_neighbours(g):
    """A few qubits with any Hamiltonian, each coupled by Z Z to some of many others. These stay as they are, up or down, and act like a field. So the
    result is that of the few qubits alone, but no window holds all the others."""
    few, others, duration, target = int(g.integers(1, 5)), int(g.integers(16, 46)), float(g.uniform(0.2, 1.2)), pick(g, [0.05, 0.03, 0.01])
    n, up = few + others, pick(g, [0.0, 0.0, 0.3])
    pairs = [(site, site + 1) for site in range(few - 1)]
    inside = random_couplings(g, few, pairs) if pairs and g.random() < 0.7 else [(1.0, {a: "X", b: "X"}) for a, b in pairs]
    bits, fields, hamiltonian = (g.random(others) < up).astype(int).tolist(), np.zeros(few), list(inside)
    centers = [0] if g.random() < 0.3 else sorted({int(g.integers(few)) for _ in range(3)})
    scale = {site: float(10 ** g.uniform(-2.3, 0)) for site in centers}
    for other in range(others):
        site = pick(g, centers)
        strength = scale[site] * float(1 + 0.1 * g.random()) / pick(g, [1, 1, 1, 1 + other]) ** 0.5
        fields[site] += strength * (1 - 2 * bits[other])
        hamiltonian.append((strength, {site: "Z", few + other: "Z"}))
    qubits, state = pt.Qubits(n), random_state(g, few)
    observable = random_strings(g, few, int(g.integers(1, 3)), 2)
    problem = pt.expectation(to_operator(qubits, observable), qubits.product_state(state + [[1 - bit, bit] for bit in bits]),
                             pt.time_evolution(to_operator(qubits, hamiltonian), duration))
    terms = inside + [(float(field), {site: "Z"}) for site, field in enumerate(fields)]
    exact = ref.mean(observable, ref.evolve(terms, duration, ref.product_state(state)))
    try:
        result = problem.compute(target_error=target, largest_window=12, method="linked_clusters")
    except ValueError:                                       # no window holds the observable
        return
    yield compared(result, exact, target)


def long_products(g):
    """Products of 3 to 12 Pauli matrices on hopping and Heisenberg chains of 16 to 60 sites, at first often at rest."""
    n, length, duration, J = int(g.integers(16, 61)), int(g.integers(3, 13)), float(g.uniform(0.5, 4)), 0.5
    first = 0 if g.random() < 0.4 else int(g.integers(n - length + 1))
    target, kind = pick(g, [0.05, 0.03, 0.01]), pick(g, ["one", "one", "two", "many"])
    sites, bits, bonds = list(range(first, first + length)), [0] * n, [(site, site + 1) for site in range(n - 1)]
    if kind == "many":
        bits, duration = g.integers(2, size=n).tolist(), duration / 2
        correlations = ref.hopping_chain([J] * (n - 1), [0] * n, bits, duration)
        D, exact = 0.0, float(np.linalg.det(np.eye(length) - 2 * correlations[np.ix_(sites, sites)]).real)
    else:
        for site in g.choice([site for site in range(n) if site not in sites], 1 + (kind == "two"), replace=False):
            bits[site] = 1
        D = J if kind == "one" and g.random() < 0.5 else 0.0
        exact = ref.few_flips(n, bonds, J, D, bits, duration, sites)
    letter = pick(g, "XYZ") if D else "Z"                    # the Heisenberg model has no special axis
    ends = {"X": ([1, 1], [1, -1]), "Y": ([1, 1j], [1, -1j]), "Z": ([1, 0], [0, 1])}[letter]
    hamiltonian = [(c, {a: p, b: p}) for a, b in bonds for c, p in ((J, "X"), (J, "Y"), (D, "Z")) if c]
    qubits = pt.Qubits(pt.Chain(n))
    problem = pt.expectation(to_operator(qubits, [(1.0, {site: letter for site in sites})]), qubits.product_state([ends[bit] for bit in bits]),
                             pt.time_evolution(to_operator(qubits, hamiltonian), duration))
    yield compared(problem.compute(target_error=target, largest_window=min(n - 1, 17), method="linked_clusters"), exact, target)
