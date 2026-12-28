"""Couplings that do not fit into the windows. Each of these problems was once reported as converged with a wrong value, or its error was far too
small, because the value changed little from one family of windows to the next."""
from itertools import combinations
from math import prod

import numpy as np
import pytest

import pathtube as pt
import reference as ref
from pathtube.left_out import LeftOut
from pathtube.windows import Graph, WindowFamilies, region_of, sites_of


def is_honest(result, exact, target):
    return abs(result.value - exact) <= (target if result.converged else np.inf)


@pytest.mark.parametrize("product", [True, False])
def test_strong_couplings_without_effect_do_not_hide_weak_ones(product):
    """Qubit 0 has strong couplings that commute with Z, and qubit 1 has very many weak ones."""
    qubits, strong, weak = pt.Qubits(50), [1 - 0.02 * k for k in range(8)], [0.01 * (1 - 0.001 * k) for k in range(40)]
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = sum(J * z[0] * z[2 + k] for k, J in enumerate(strong)) + sum(J * z[1] * z[10 + k] for k, J in enumerate(weak))
    observable, target = (z[0] * x[1], 0.01) if product else (z[0] + x[1], 0.03)
    problem = pt.expectation(observable, qubits.product_state([[1, 0], [1, 1]] + [[1, 0]] * 48), pt.time_evolution(hamiltonian, 1.0))
    exact = np.cos(2 * sum(weak)) + (not product)
    assert is_honest(problem.compute(method="linked_clusters", target_error=target, largest_window=16), exact, target)


def test_many_partners_of_a_neighbour():
    """The observable has a single partner, and this one has 40."""
    qubits, couplings = pt.Qubits(42), 0.02 * (1 - 0.01 * np.arange(40) / 40)
    hamiltonian = qubits.pauli_x[0] * qubits.pauli_x[1] + sum(float(J) * qubits.pauli_z[1] * qubits.pauli_z[2 + k] for k, J in enumerate(couplings))
    problem, field = pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0)), couplings.sum()
    exact = 1 - 2 / (1 + field ** 2) * np.sin(np.sqrt(1 + field ** 2)) ** 2
    assert is_honest(problem.compute(method="linked_clusters", target_error=0.03, largest_window=16), exact, 0.03)


@pytest.mark.parametrize("partners, others, exchange, weak, duration, target", [(2, 8, 0.5, 0.02, 1.5, 0.03), (4, 8, 0.6, 0.096, 0.9, 0.05)])
def test_partners_of_several_neighbours(partners, others, exchange, weak, duration, target):
    """Those of one neighbour fit into a window, but those of all of them do not. They are at rest, and therefore act like a field."""
    qubits, first = pt.Qubits(1 + partners + partners * others), 1 + partners
    core = [(exchange, {0: letter, hub: letter}) for hub in range(1, first) for letter in "XY"]
    couplings = {(hub, first + (hub - 1) * others + k): weak * (1 - 0.01 * k - 0.001 * hub) for hub in range(1, first) for k in range(others)}
    fields = [(sum(J for pair, J in couplings.items() if pair[0] == hub), {hub: "Z"}) for hub in range(1, first)]
    hamiltonian = sum(J * p[0] * p[hub] for J, terms in core for hub, letter in terms.items() if hub
                      for p in [{"X": qubits.pauli_x, "Y": qubits.pauli_y}[letter]])
    hamiltonian += sum(J * qubits.pauli_z[a] * qubits.pauli_z[b] for (a, b), J in couplings.items())
    problem = pt.expectation(qubits.pauli_z[0], qubits.computational_basis_state([1] + [0] * (qubits.number_of_qubits - 1)),
                             pt.time_evolution(hamiltonian, duration))
    exact = ref.mean([(1.0, {0: "Z"})], ref.evolve(core + fields, duration, ref.product_state([[0, 1]] + [[1, 0]] * partners)))
    assert is_honest(problem.compute(method="linked_clusters", target_error=target, largest_window=12), exact, target)


@pytest.mark.parametrize("tiny", [0.0, 1e-6])
def test_a_distant_hub_among_many_weak_couplings(tiny):
    """How many partners a qubit has says little, because the couplings can be weak: here those of the observable, but not those of qubit 2."""
    qubits, couplings = pt.Qubits(43), 0.02 * (1 - 0.01 * np.arange(40) / 40)
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    hamiltonian = x[0] * x[1] + y[1] * y[2] + sum(float(J) * z[2] * z[3 + k] for k, J in enumerate(couplings))
    if tiny:
        hamiltonian += sum(tiny * (1 + k / 100) * z[0] * z[3 + k] for k in range(40))
    problem = pt.expectation(z[0], qubits.all_zeros(), pt.time_evolution(hamiltonian, 1.0))
    core = [(1.0, {0: "X", 1: "X"}), (1.0, {1: "Y", 2: "Y"}), (float(couplings.sum()), {2: "Z"})]
    exact = ref.mean([(1.0, {0: "Z"})], ref.evolve(core, 1.0, ref.product_state([[1, 0]] * 3)))
    assert is_honest(problem.compute(method="linked_clusters", target_error=0.03, largest_window=12), exact, 0.03)


def test_hundreds_of_strong_couplings():
    """The sum over all sets of partners is larger than any floating-point number."""
    qubits, couplings = pt.Qubits(701), np.pi + 1e-3 * (1 + np.arange(700) / 1400)
    hamiltonian = sum(float(J) * qubits.pauli_z[0] * qubits.pauli_z[k + 1] for k, J in enumerate(couplings))
    problem = pt.expectation(qubits.pauli_x[0], qubits.product_state([[1, 1]] + [[1, 0]] * 700), pt.time_evolution(hamiltonian, 1.0, time_step=1.0))
    assert is_honest(problem.compute(method="linked_clusters", target_error=0.05, largest_window=7), np.cos(2 * couplings.sum()), 0.05)


@pytest.mark.parametrize("first, length, flipped", [(0, 8, 13), (3, 12, 19), (4, 12, 0)])
def test_a_long_product_at_rest(first, length, flipped):
    """A single flipped spin arrives from outside of the windows. The second initial state has to notice this although the product is long."""
    qubits, sites, bonds = pt.Qubits(pt.Chain(20)), list(range(first, first + length)), [(site, site + 1) for site in range(19)]
    hamiltonian = sum(0.5 * p[a] * p[b] for a, b in bonds for p in (qubits.pauli_x, qubits.pauli_y))
    bits = [int(site == flipped) for site in range(20)]
    observable = prod(qubits.pauli_z[site] for site in sites)
    problem = pt.expectation(observable, qubits.computational_basis_state(bits), pt.time_evolution(hamiltonian, 4.0))
    exact = ref.few_flips(20, bonds, 0.5, 0.0, bits, 4.0, sites)
    assert is_honest(problem.compute(method="linked_clusters", target_error=0.05, largest_window=18), exact, 0.05)


@pytest.mark.parametrize("length, flipped, duration, other", [(8, 17, 6.0, 0.0), (3, 11, 4.5, 0.0), (8, 15, 5.0, 0.5), (8, 15, 5.0, 0.1)])
def test_a_long_product_that_has_decayed_in_the_second_state(length, flipped, duration, other):
    """What arrives late makes a small change there, because little of the product is left. A second product with another axis, whose value is zero
    here because the number of flipped spins is conserved, must not keep the second state from following the first one."""
    n = 24
    qubits, bonds = pt.Qubits(pt.Chain(n)), [(site, site + 1) for site in range(n - 1)]
    hamiltonian = sum(0.5 * p[a] * p[b] for a, b in bonds for p in (qubits.pauli_x, qubits.pauli_y))
    bits = [int(site == flipped) for site in range(n)]
    observable = prod(qubits.pauli_z[site] for site in range(length)) + other * prod(qubits.pauli_x[site] for site in range(length))
    problem = pt.expectation(observable, qubits.computational_basis_state(bits), pt.time_evolution(hamiltonian, duration))
    exact = ref.few_flips(n, bonds, 0.5, 0.0, bits, duration, list(range(length)))
    assert is_honest(problem.compute(method="linked_clusters", target_error=0.05, largest_window=16), exact, 0.05)


@pytest.mark.parametrize("other", ["a constant", "a qubit at rest", "another product"])
def test_nothing_else_in_the_observable_hides_that_a_long_product_has_decayed(other):
    """These do not decay in the second state, and before, only the value of the whole observable was looked at."""
    n, length, flipped, duration = 28, 4, 11, 5.0
    qubits, bonds = pt.Qubits(n), [(site, site + 1) for site in range(23)]
    hamiltonian = sum(0.5 * p[a] * p[b] for a, b in bonds for p in (qubits.pauli_x, qubits.pauli_y))
    bits = [int(site == flipped) for site in range(n)]
    rest = {"a constant": 1.0, "a qubit at rest": qubits.pauli_z[27],
            "another product": prod(qubits.pauli_z[site] for site in (24, 25, 26, 27))}[other]
    observable = 0.5 * prod(qubits.pauli_z[site] for site in range(length)) + 0.5 * rest
    problem = pt.expectation(observable, qubits.computational_basis_state(bits), pt.time_evolution(hamiltonian, duration))
    exact = 0.5 * ref.few_flips(24, bonds, 0.5, 0.0, bits[:24], duration, list(range(length))) + 0.5
    assert is_honest(problem.compute(method="linked_clusters", target_error=0.05, largest_window=16), exact, 0.05)


def test_long_products_that_cancel_have_not_decayed():
    """Their sum is zero in the second state, but each of them is not."""
    qubits = pt.Qubits(40)
    x, z = qubits.pauli_x, qubits.pauli_z
    hamiltonian = sum(z[site] * z[site + 1] for site in range(39)) + 0.9 * sum(x) + 0.3 * sum(z)
    state = qubits.product_state([[np.cos(angle), np.sin(angle)] for angle in np.random.default_rng(1).uniform(0, 3, 40)])
    observable = z[18] * z[19] * z[20] - z[20] * z[21] * z[22]
    problem = pt.expectation(observable, state, pt.time_evolution(hamiltonian, 0.05))
    assert problem.compute(method="linked_clusters", target_error=1e-4, largest_window=12).converged


def test_a_product_that_is_small_in_the_given_state():
    """The second state shows that the value has settled, and has to be followed for this in the largest windows."""
    n, sites, bits = 40, slice(17, 21), [site % 2 for site in range(40)]
    qubits = pt.Qubits(n)
    hamiltonian = sum(0.25 * p[site] * p[site + 1] for site in range(n - 1) for p in (qubits.pauli_x, qubits.pauli_y))
    correlations = ref.hopping_chain([0.25] * (n - 1), [0] * n, bits, 3.0)[sites, sites]
    problem = pt.expectation(prod(qubits.pauli_z[site] for site in range(17, 21)), qubits.neel_state(), pt.time_evolution(hamiltonian, 3.0))
    result = problem.compute(method="linked_clusters", target_error=0.01, largest_window=17)
    assert result.converged and abs(result.value - np.linalg.det(np.eye(4) - 2 * correlations).real) < result.estimated_error


def test_a_term_on_a_qubit_without_couplings():
    """Its number is larger than that of all others."""
    qubits = pt.Qubits(60)
    hamiltonian = sum(0.3 / (b - a) ** 3 * qubits.pauli_z[a] * qubits.pauli_z[b] for a, b in combinations(range(20), 2))
    state, evolution = [[1, 0]] * 60, pt.time_evolution(hamiltonian, 1.0)
    state[10] = [1, 1]
    alone, both = (pt.expectation(observable, qubits.product_state(state), evolution).compute(method="linked_clusters", largest_window=12)
                   for observable in (qubits.pauli_x[10], qubits.pauli_x[10] * qubits.pauli_z[59]))
    assert both.value == pytest.approx(alone.value, abs=alone.estimated_error + both.estimated_error)


def test_couplings_to_near_neighbours_leave_nothing_out():
    """Also not on lattices where the partners of all neighbours of a qubit do not fit into a window, or if a site is coupled to two of the term."""
    for lattice in (pt.TriangularLattice(9, 9), pt.SquareLattice(9, 9)):
        for term in ([40], [40, 41], [40, 42], [40, 50]):
            support = region_of(term)
            families = WindowFamilies(Graph({tuple(bond): 0.6 for bond in lattice.bonds}), [support], 18)
            sizes = [size for size in families.sizes if size >= 14]
            assert sizes and not LeftOut(families, [(1.0, support)]).parts(sizes)[0].any()


def test_the_derivative_with_respect_to_a_coupling_between_all_qubits():
    """The couplings fall off quickly, but the perturbation does not."""
    n, center, duration, h = 30, 15, 0.2, 1e-5
    distances = abs(np.subtract.outer(np.arange(n), np.arange(n))) + np.eye(n)
    couplings, everywhere = 0.7 / distances ** 6 * (1 - np.eye(n)), 1 - np.eye(n)
    qubits, state = pt.Qubits(n), [[1, 0]] * n
    state[center] = [1, 1j]                                  # X after the rotation of Y by 90 degrees: the same as Y with the state [1, 1]
    ising = lambda table: sum(float(table[i, j]) * qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in combinations(range(n), 2))
    problem = pt.expectation(qubits.pauli_x[center], qubits.product_state(state), pt.time_evolution(ising(couplings), duration))
    found = problem.compute(method="linked_clusters", target_error=0.01, largest_window=9).derivative(ising(everywhere))
    exact = (ref.ising_without_fields(couplings + h * everywhere, duration, state, center)
             - ref.ising_without_fields(couplings - h * everywhere, duration, state, center)) / (2 * h)
    assert abs(found.value - exact) < found.estimated_error


def test_no_site_near_a_term_is_passed_over_too_early(monkeypatch):
    """Those that cannot count are not looked at, which must not make a difference."""
    g, looked_at = np.random.default_rng(5), 0
    for _ in range(60):
        n = int(g.integers(10, 15))
        strengths = {pair: float(10 ** g.uniform(-3, 0)) for pair in combinations(range(n), 2) if g.random() < 0.6}
        families = WindowFamilies(Graph(strengths), [1], 8)
        if len(families.sizes) < 3:
            continue
        found = LeftOut(families, [(1.0, 1)]).parts(families.sizes)
        with monkeypatch.context() as patch:
            patch.setattr(LeftOut, "crowded_too_little", lambda *arguments: False)
            expected = LeftOut(families, [(1.0, 1)]).parts(families.sizes)
        looked_at += 1
        assert all(np.array_equal(one, other) for one, other in zip(found, expected))
    assert looked_at > 20


def test_the_part_that_is_left_out():
    """Against its definition, the sum over all sets of partners, on random graphs."""
    g = np.random.default_rng(3)
    for _ in range(40):
        n = int(g.integers(6, 11))
        strengths = {pair: float(g.uniform(0.01, 1.3)) for pair in combinations(range(n), 2) if g.random() < 0.4}
        graph = Graph(strengths)
        support = region_of(int(site) for site in g.choice(n, int(g.integers(1, 3)), replace=False))
        if not any(support >> site & 1 for pair in strengths for site in pair):
            continue
        families = WindowFamilies(graph, [support], n - 1)
        for size in families.sizes:
            left_out, windows = LeftOut(families, [(1.0, support)]), families.holding(support, size)
            for (region, _), (part,) in ((place, left_out.part(support, size, place)[0]) for place in left_out.places(support)):
                factors = {}
                for (a, b), strength in strengths.items():
                    for site, other in ((a, b), (b, a)):
                        if region >> site & 1 and not (region | support) >> other & 1:
                            factors[other] = factors.get(other, 0.0) + 2 * strength
                if region & support and region != support and region & ~support:            # the sites around the term: only weak couplings
                    strongest = max(s for (a, b), s in strengths.items() if (support >> a & 1) != (support >> b & 1))
                    strong = {site for (a, b), s in strengths.items() if s > strongest / 2 for site, other in ((a, b), (b, a)) if region >> other & 1}
                    factors = {site: factor for site, factor in factors.items() if site not in strong}
                missing = everything = 0.0
                for number in range(len(factors) + 1):
                    for partners in combinations(factors, number):
                        weight = prod(min(factors[site], 2.0) for site in partners)
                        together = region_of(partners) | (region if partners and not region & support else 0)
                        everything += weight
                        missing += weight * (not any(window & together == together for window in windows))
                too_small = not region & support and len(factors) + 1 + len(sites_of(support)) <= size
                assert part == pytest.approx(0 if too_small else missing / everything, abs=1e-9)
