"""Random states, operators, circuits and models, for PathTube and for the program that it is compared with (see random_problems.py)."""
from itertools import combinations

import numpy as np

import pathtube as pt
import reference as ref

LATTICES = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (2, 2), (2, 3), (3, 2), (2, 4), (3, 3), (4, 2), (2, 5)]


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
    return n, lattice, random_couplings(g, n, pairs)


def random_couplings(g, n, pairs):
    strength, kind, uniform, terms = float(g.uniform(0.2, 1.2)), int(g.integers(5)), g.random() < 0.6, []
    for a, b in pairs:
        J = strength if uniform else float(strength * g.uniform(-1, 1))
        terms += [[(J, {a: "Z", b: "Z"})],
                  [(J, {a: "X", b: "X"}), (J, {a: "Y", b: "Y"}), (0.7 * J, {a: "Z", b: "Z"})],
                  [(J, {a: p, b: p}) for p in "XYZ"],
                  [(J, {a: pick(g, "XYZ"), b: pick(g, "XYZ")})],
                  [(J * float(g.uniform(-1, 1)), {a: p, b: q}) for p in "XYZ" for q in "XYZ" if g.random() < 0.4]][kind]
    terms += [(0.8 if uniform else float(g.uniform(-1, 1)), {q: p}) for p in pick(g, ["X", "XZ", "XYZ", ""]) for q in range(n)]
    return terms or [(1.0, {0: "X"})]


def random_graph(g, fewest, most):
    """(number of qubits, pairs of neighbours) of a piece of a lattice that is not a square one, of a ring, a tree, or a graph without order."""
    n, kind = int(g.integers(fewest, most + 1)), pick(g, ["honeycomb", "triangular", "kagome", "heavy hexagons", "ring", "tree", "hubs", "random"])
    cells = [(row, column) for row in range(-6, 7) for column in range(-6, 7)]
    if kind == "honeycomb":
        pairs = [((*c, 0), (c[0] - dr, c[1] - dc, 1)) for c in cells for dr, dc in ((0, 0), (1, 0), (0, 1))]
    elif kind == "triangular":
        pairs = [(c, (c[0] + dr, c[1] + dc)) for c in cells for dr, dc in ((1, 0), (0, 1), (1, -1))]
    elif kind == "kagome":
        pairs = [pair for r, c in cells for corners in (((r, c, 0), (r, c, 1), (r, c, 2)), ((r, c, 0), (r - 1, c, 1), (r, c - 1, 2)))
                 for pair in combinations(corners, 2)]
    elif kind == "heavy hexagons":
        pairs = [((r, c, 0), (r, c, 2 + k)) for r, c in cells for k in range(3)]
        pairs += [((r, c, 2 + k), (r - dr, c - dc, 1)) for r, c in cells for k, (dr, dc) in enumerate(((0, 0), (1, 0), (0, 1)))]
    elif kind == "ring":
        width = pick(g, [1, 2, 3])
        n -= n % width
        pairs = [(site, (site + width) % n) for site in range(n)] + [(site, site + 1) for site in range(n) if site % width < width - 1]
    elif kind == "tree":
        pairs = [(site, int(g.integers(max(0, site - 5), site))) for site in range(1, n)]
    elif kind == "hubs":                                                 # who has many neighbours gets more
        pairs = [(0, 1)]
        for site in range(2, n):
            pairs.append((site, pick(g, [end for pair in pairs for end in pair])))
    else:
        pairs = [(site, (site + 1) % n) for site in range(n)] + [tuple(pair) for pair in g.permutation(n)[:n // 4 * 2].reshape(-1, 2).tolist()]
    neighbours = {}
    for a, b in pairs:
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    found = [next(site for site in ((0, 0, 0), (0, 0), 0) if site in neighbours)]
    for site in found:                                                   # the piece grows around the first site
        found += [other for other in sorted(neighbours[site]) if other not in found]
        if len(found) >= n:
            break
    names = found[:n] if g.random() < 0.5 else [found[k] for k in g.permutation(n)]
    number = {name: index for index, name in enumerate(names)}
    return n, sorted({tuple(sorted((number[a], number[b]))) for a, b in pairs if a in number and b in number and a != b})


def compared(result, exact, target=None, **more):
    return dict(value=float(result.value), error=float(result.estimated_error), exact=float(exact), target=target,
                converged=bool(target and result.converged), method=type(result).__name__, **more)
