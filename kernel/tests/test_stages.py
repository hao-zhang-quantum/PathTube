"""The evolution of state vectors in stages, and the measurement of many strings, against the NumPy kernel gate by gate."""
import numpy as np
import pathtube as pt
import pytest
from pathtube import state_vector
from pathtube.evolution import Evolution
from pathtube.gate_table import GateTable
from pathtube.sparse_state import number_of_threads

KINDS = {False: ("general", "parity", "diagonal", "exchange", "single", "single diagonal"),
         True: ("exchange", "heisenberg", "diagonal", "single diagonal")}


def unitary(generator, size):
    return np.linalg.qr(generator.normal(size=(size, size)) + 1j * generator.normal(size=(size, size)))[0]


def matrix_of(kind, generator):
    phases, matrix = np.exp(1j * generator.uniform(0, 6, 4)), np.zeros((4, 4), dtype=complex)
    if kind == "single":
        matrix[:2, :2] = unitary(generator, 2)
    elif kind == "single diagonal":
        matrix[:2, :2] = np.diag(phases[:2])
    elif kind == "general":
        matrix = unitary(generator, 4)
    elif kind == "diagonal":
        matrix = np.diag(phases)
    else:
        matrix[1:3, 1:3], matrix[0, 0], matrix[3, 3] = unitary(generator, 2), phases[0], phases[0 if kind == "heisenberg" else 1]
        if kind == "parity":
            matrix[np.ix_([0, 3], [0, 3])] = unitary(generator, 2)
    return matrix


@pytest.mark.parametrize("seed", range(40))
def test_random_gates(seed):
    generator = np.random.default_rng(seed)
    qubits, conserving = int(generator.integers(2, 16)), seed % 2 == 1
    ones = int(generator.integers(0, qubits + 1)) if conserving else -1
    compiled, plain = state_vector.Basis(qubits, ones), state_vector.NumpyBasis(qubits, ones)
    known = [(kind, matrix_of(kind, generator)) for kind in KINDS[conserving] for _ in range(4)]
    pairs, matrix_numbers = [], []
    for _ in range(int(generator.integers(0, 120))):
        number, first = int(generator.integers(len(known))), int(generator.integers(qubits))
        other = first + 1 if generator.random() < 0.7 else int(generator.integers(qubits))          # mostly neighbours
        second = other % qubits if other % qubits != first else (first + 1) % qubits
        first, second = pairs[-1] if pairs and generator.random() < 0.2 else (first, second)         # sometimes the same qubits again
        pairs.append((first, first if known[number][0].startswith("single") else second))
        matrix_numbers.append(number)
        if known[number][0].startswith("single") or pairs[-1][0] != pairs[-1][1]:
            continue
        pairs.pop()
        matrix_numbers.pop()
    gates = np.array(pairs, dtype=np.int64).reshape(-1, 2), np.array(matrix_numbers, dtype=np.int64), np.array([matrix for _, matrix in known])
    ends = sorted(generator.integers(0, len(pairs) + 1, 3).tolist()) + [len(pairs)]
    flips, signs = (generator.integers(0, 2 ** qubits, 12).tolist() + [1 << q for q in range(qubits)] + [0] * qubits + [3, 3],
                    generator.integers(0, 2 ** qubits, 12).tolist() + [0] * qubits + [1 << q for q in range(qubits)] + [0, 3])
    state = generator.normal(size=plain.size) + 1j * generator.normal(size=plain.size)
    state /= np.linalg.norm(state)
    results = [state.copy() for _ in range(3)]
    values = [compiled.evolve(results[0], *gates, ends, flips, signs, 3), plain.evolve(results[1], *gates, ends, flips, signs)]
    compiled.apply(results[2], pairs, gates[2][gates[1]], 2)
    assert np.allclose(*values, atol=1e-12) and np.allclose(results[0], results[1], atol=1e-12) and np.allclose(results[2], results[1], atol=1e-12)


@pytest.mark.parametrize("seed", range(16))
def test_the_way_back(seed):
    """The matrices that the derivatives are made of, and both states afterwards."""
    generator = np.random.default_rng(200 + seed)
    qubits, conserving = int(generator.integers(2, 16)), seed % 2 == 1
    ones = int(generator.integers(0, qubits + 1)) if conserving else -1
    compiled, plain = state_vector.Basis(qubits, ones), state_vector.NumpyBasis(qubits, ones)
    kinds = [kind for kind in KINDS[conserving] if not kind.startswith("single")]
    matrices = np.array([matrix_of(kind, generator) for kind in kinds for _ in range(4)])
    pairs, sequence = np.array([generator.permutation(qubits)[:2] for _ in matrices]), generator.integers(0, len(matrices), 40)
    states = generator.normal(size=(2, plain.size)) + 1j * generator.normal(size=(2, plain.size))
    states /= np.linalg.norm(states, axis=1)[:, None]
    copies = [[state.copy() for state in states] for _ in range(3)]
    found = [basis.carry_back(*pair, pairs[sequence], sequence, matrices, threads)
             for basis, pair, threads in zip((compiled, compiled, plain), copies, (3, 1, 1))]
    assert np.array_equal(found[0], found[1]) and np.allclose(found[0], found[2], atol=1e-12)
    assert np.allclose(copies[0], copies[2], atol=1e-12)


@pytest.mark.parametrize("ones", [-1, 1])
def test_long_products(ones):
    """Hundreds of gates on the same two qubits, all of which become one."""
    generator, basis = np.random.default_rng(8), state_vector.Basis(2, ones)
    matrices, state = np.array([matrix_of("exchange", generator) for _ in range(5)]), np.zeros(basis.size, dtype=complex)
    state[1] = 1
    basis.evolve(state, [(0, 1), (1, 0)] * 250, np.arange(500) % 5, matrices, [500], [], [], 1)
    assert np.linalg.norm(state) == pytest.approx(1, abs=1e-12)


def random_circuit(qubits, generator, gates):
    """Rotations of one qubit, diagonal gates and others in any order, so that they can join each other in all ways."""
    found = []
    for _ in range(gates):
        first, second = generator.permutation(qubits)[:2].tolist()
        kind = generator.integers(6)
        found.append([pt.gates.unitary(unitary(generator, 2), first), pt.gates.unitary(np.diag(np.exp(1j * generator.uniform(0, 6, 2))), first),
                      pt.gates.unitary(np.diag(np.exp(1j * generator.uniform(0, 6, 4))), first, second),
                      pt.gates.unitary(np.diag(np.exp(1j * generator.uniform(0, 6, 4))), first, second),
                      pt.gates.unitary(unitary(generator, 4), first, second),
                      pt.gates.unitary(unitary(generator, 2), first)][kind])
    return pt.Circuit(found)


@pytest.mark.parametrize("seed", range(20))
def test_gates_that_join_others(seed):
    generator = np.random.default_rng(100 + seed)
    qubits = pt.Qubits(int(generator.integers(2, 6)) if seed % 2 else 12)
    circuit = random_circuit(qubits.number_of_qubits, generator, 60)
    strings = [((q, letter),) for q in range(qubits.number_of_qubits) for letter in "XYZ"]
    times = sorted({gate.time for gate in circuit.gates})
    values = [state_vector.StateVector(pt.expectation(qubits.pauli_z[0], qubits.all_zeros(), circuit), keep_all=True, compiled=compiled)
              .expectation_values(strings, times) for compiled in (True, False)]
    assert np.allclose(*values, atol=1e-11)
    assert values[0].shape == (len(times), len(strings)) and np.abs(values[0]).max() <= 1 + 1e-12


@pytest.mark.parametrize("ones", [-1, 9])
def test_threads_change_nothing(ones):
    generator, basis = np.random.default_rng(5), state_vector.Basis(18, ones)
    pairs = [(i, (i + 1 + i % 3) % 18) for i in range(18)] * 4
    matrices = np.array([matrix_of("exchange" if ones >= 0 or k % 3 else "general", generator) for k in range(len(pairs))])
    state = generator.normal(size=basis.size) + 1j * generator.normal(size=basis.size)
    results = []
    for threads in (1, max(4, number_of_threads())):
        psi = state.copy()
        results.append((basis.evolve(psi, pairs, np.arange(72), matrices, [20, 72], [0, 3, 1 << 17], [5, 0, 1 << 17], threads), psi))
    assert np.array_equal(results[0][0], results[1][0]) and np.array_equal(results[0][1], results[1][1])


def test_input_is_checked():
    basis, amplitudes, matrices = state_vector.Basis(4, 2), np.zeros(6, dtype=complex), np.array([np.eye(4)] * 2, dtype=complex)
    good = ([[0, 1], [2, 3]], [0, 1], matrices, [1, 2], [0], [1], 1)
    assert basis.evolve(amplitudes, *good).shape == (2, 1)
    flip = np.zeros((1, 4, 4), dtype=complex)
    flip[0, 0, 1] = flip[0, 1, 0] = 1
    for bad in (([[0, 1], [2, 4]], *good[1:]), (good[0], [0, 2], *good[2:]), (good[0], [-1, 0], *good[2:]), (good[0], [0], *good[2:]),
                (*good[:2], np.zeros((2, 2, 2)), *good[3:]), (*good[:3], [2, 1], *good[4:]), (*good[:3], [3], *good[4:]),
                (*good[:4], [0, 1], *good[5:]), ([[0, 0]], [0], flip, [1], [0], [1], 1), ([[0, 1]], [0], flip, [1], [0], [1], 1)):
        with pytest.raises(ValueError):
            basis.evolve(amplitudes, *bad)
    for bad in ((np.array([[0.9, 1.9]]), [0]), ([[0, 1]], np.array([0.7]))):
        with pytest.raises(TypeError):
            basis.evolve(amplitudes, *bad, matrices, [1], [0], [1], 1)
    for pairs in ([[0, 1], [1, 0]], [[0, 1], [1, 1]]):              # one matrix, but not the same two qubits in the same order
        with pytest.raises(ValueError):
            basis.carry_back(amplitudes, amplitudes.copy(), pairs, [0, 0], matrices, 1)


@pytest.mark.parametrize("qubits, ones", [(4, 2), (4, -1), (14, 3), (12, -1)])
def test_many_gates(qubits, ones):
    """More than are read at once, and more than fit into a stage, between qubits that change all the time."""
    generator = np.random.default_rng(qubits)
    compiled, plain = state_vector.Basis(qubits, ones), state_vector.NumpyBasis(qubits, ones)
    matrices, count = np.array([matrix_of("exchange" if k % 3 else "diagonal", generator) for k in range(9)]), 9000
    pairs, numbers = np.array([generator.permutation(qubits)[:2] for _ in range(count)]), generator.integers(0, 9, count)
    state = generator.normal(size=plain.size) + 1j * generator.normal(size=plain.size)
    states = [state / np.linalg.norm(state) for _ in range(2)]
    values = [basis.evolve(psi, pairs, numbers, matrices, [700, count], [0, 3], [1, 0], 2) for basis, psi in zip((compiled, plain), states)]
    assert np.allclose(*values, atol=1e-10) and np.allclose(*states, atol=1e-10)


def test_a_sign_on_the_last_qubit():
    """The basis of 63 qubits with a single one."""
    generator, strings = np.random.default_rng(2), ([0, 0, 1 | 1 << 62], [1 << 62, 1, 1 << 62])
    state = generator.normal(size=63) + 1j * generator.normal(size=63)
    values = [basis(63, 1).expectation_values(state / np.linalg.norm(state), *strings, 1) for basis in (state_vector.Basis, state_vector.NumpyBasis)]
    assert np.allclose(*values, atol=1e-13) and abs(values[0][0]) < 1


def test_windows_share_a_table():
    qubits = pt.Qubits(pt.SquareLattice(3, 4))
    hamiltonian = sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds) + 1.5 * sum(qubits.pauli_x)
    evolution = pt.time_evolution(hamiltonian, 0.5, time_step=0.1)
    table, number = GateTable(evolution), {6: 0, 2: 1, 5: 2, 3: 3}
    indices = [index for index, gate in enumerate(evolution.gates) if set(gate.qubits) <= set(number)]
    alone = GateTable(Evolution([evolution.gates[index].relabelled(number) for index in indices], evolution.duration))
    window = table.window(np.array(indices), number)
    assert np.array_equal(window.qubits, alone.qubits) and not window.conserves_ones()
    assert np.array_equal(window.matrices[window.matrix_of], alone.matrices[alone.matrix_of])
    assert table.ends([0.0, 0.1, 0.5]).tolist() == [0, sum(gate.time < 0.15 for gate in evolution.gates), len(evolution.gates)]
