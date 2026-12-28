import numpy as np
import pytest

import pathtube as pt
from pathtube.evolution import layers_of, split_by_support

LATTICES = [pt.SquareLattice(5, 7), pt.TriangularLattice(6, 5), pt.HoneycombLattice(3, 4), pt.HeavyHexLattice(4, 3), pt.KagomeLattice(4, 3)]
MOST_NEIGHBOURS = [4, 6, 3, 3, 4]


def neighbours(lattice):
    counts = np.zeros(len(lattice), dtype=int)
    for bond in lattice.bonds:
        counts[list(bond)] += 1
    return counts


@pytest.mark.parametrize("lattice", LATTICES)
def test_the_bonds_are_the_pairs_of_sites_at_distance_one(lattice):
    """The coordinates know nothing of the bonds, so this finds every bond that is missing or wrong."""
    points = np.array(lattice.coordinates)
    distances = np.linalg.norm(points[:, None] - points[None], axis=2)
    assert distances[~np.eye(len(points), dtype=bool)].min() == pytest.approx(1)
    assert sorted(lattice.bonds) == [(i, j) for i in range(len(points)) for j in range(i + 1, len(points)) if abs(distances[i, j] - 1) < 1e-9]


@pytest.mark.parametrize("lattice", LATTICES)
def test_every_direction_has_its_own_list(lattice):
    points = np.array(lattice.coordinates)
    for bonds in lattice.bonds_by_direction:
        for first, second in bonds:
            angles = [np.degrees(np.arctan2(*(points[b] - points[a])[::-1])) % 180 for a, b in (bonds[0], (first, second))]
            assert min(abs(angles[0] - angles[1]), 180 - abs(angles[0] - angles[1])) < 1e-6


@pytest.mark.parametrize("lattice, most", zip(LATTICES, MOST_NEIGHBOURS))
def test_a_site_in_the_middle_has_all_its_neighbours(lattice, most):
    counts = neighbours(lattice)
    assert counts.max() == most and counts.min() >= 1
    if not isinstance(lattice, pt.HeavyHexLattice):                     # there half of the sites lie on an edge between two others
        assert counts[lattice.center] == most
    assert [lattice.site(*lattice.position(site)) for site in range(len(lattice))] == list(range(len(lattice)))


def test_numbers_of_sites():
    assert len(pt.HoneycombLattice(1, 1)) == 6 and len(pt.HoneycombLattice(1, 1).bonds) == 6
    assert len(pt.HeavyHexLattice(1, 1)) == 12 and len(pt.HeavyHexLattice(1, 1).bonds) == 12
    assert len(pt.HoneycombLattice(3, 4)) == 2 * 3 * 4 + 2 * 3 + 2 * 4
    honeycomb = pt.HoneycombLattice(3, 4)
    assert len(pt.HeavyHexLattice(3, 4)) == len(honeycomb) + len(honeycomb.bonds)
    assert len(pt.KagomeLattice(1, 1)) == 3 and len(pt.TriangularLattice(2, 2).bonds) == 5


def test_opposite_neighbours():
    for lattice in LATTICES:
        if isinstance(lattice, (pt.TriangularLattice, pt.KagomeLattice)):
            with pytest.raises(ValueError, match="odd length"):
                pt.Qubits(lattice).neel_state()
        else:
            ones = [abs(state[1]) for state in pt.Qubits(lattice).neel_state().single_qubit_states]
            assert ones[0] == 0 and all(ones[i] + ones[j] == 1 for i, j in lattice.bonds)


def test_the_sites_of_a_chain_are_numbers():
    chain = pt.Chain(5)
    assert [chain.position(site) for site in range(5)] == [chain.site(site) for site in range(5)] == list(range(5)) and chain.site(0, 3) == 3
    for wrong in (lambda: chain.site(5), lambda: chain.site(-1), lambda: chain.position(7), lambda: chain.site(1, 0)):
        with pytest.raises(IndexError):
            wrong()


def test_any_graph_is_a_lattice():
    lattice = pt.Lattice([(0, 1), (1, 2), (2, 0), (2, 3)])
    qubits = pt.Qubits(lattice)
    assert len(qubits) == 4 and lattice.bonds == [(0, 1), (1, 2), (2, 0), (2, 3)]
    assert len(pt.Lattice([(0, 1)], number_of_sites=5)) == 5
    assert lattice.site(3) == lattice.position(3) == 3 and qubits.pauli_z[3].terms == qubits.pauli_z[lattice.site(3)].terms
    assert pt.Lattice([(0, 1), (1, 2)], coordinates=np.array([[0, 0], [1, 0], [2, 0]])).center == 1
    for wrong in (lambda: pt.Lattice([(0, 0)]), lambda: pt.Lattice([(0, 1), (1, 0)]), lambda: pt.Lattice([(-1, 0)]), lambda: pt.Lattice([]),
                  lambda: pt.Lattice([(0, 7)], number_of_sites=5), lambda: lattice.center, lambda: pt.KagomeLattice(0, 3)):
        with pytest.raises(ValueError):
            wrong()
    with pytest.raises(TypeError):
        qubits.pauli_z[0, 1]
    with pytest.raises(IndexError):
        pt.KagomeLattice(2, 2).site(0, 0, 3)


@pytest.mark.parametrize("lattice, layers", zip(LATTICES, [4, 6, 4, None, 5]))
def test_exchange_needs_few_layers(lattice, layers):
    """No more than one or two above the number of neighbours, which is the smallest that is possible."""
    qubits = pt.Qubits(lattice)
    parts = split_by_support(sum(qubits.pauli_x[i] * qubits.pauli_x[j] + qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in lattice.bonds))
    found = layers_of([parts])
    assert layers is None or len(found) == layers
    for layer in found:
        ends = [site for pair in layer for site in pair]
        assert len(set(ends)) == len(ends)
