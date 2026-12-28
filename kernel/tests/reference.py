"""Exact answers for small problems, from textbook definitions and NumPy alone. Nothing here comes from PathTube.

A problem is plain data. An operator is a list of (coefficient, {qubit: letter}). A state is a list of two amplitudes for every qubit.
Qubit 0 is the first axis of the state tensor. A two-qubit matrix is written in the order |first second> = 00, 01, 10, 11."""
from itertools import combinations, product

import numpy as np

PAULI = {"I": np.eye(2, dtype=complex), "X": np.array([[0, 1], [1, 0]], dtype=complex), "Y": np.array([[0, -1j], [1j, 0]]),
         "Z": np.diag([1.0 + 0j, -1])}


def product_state(amplitudes):
    psi = np.ones(1, dtype=complex)
    for pair in amplitudes:
        pair = np.asarray(pair, dtype=complex)
        psi = np.kron(psi, pair / np.sqrt(np.sum(abs(pair) ** 2)))
    return psi.reshape((2,) * len(amplitudes))


def act(matrix, qubits, psi):
    k = len(qubits)
    psi = np.tensordot(np.asarray(matrix, dtype=complex).reshape((2,) * (2 * k)), psi, (range(k, 2 * k), qubits))
    return np.moveaxis(psi, range(k), qubits)


def inverse(gates):
    return [(matrix.conj().T, qubits) for matrix, qubits in reversed(gates)]


def act_operator(terms, psi):
    total = np.zeros_like(psi)
    for coefficient, string in terms:
        part = psi
        for qubit, letter in string.items():
            part = act(PAULI[letter], [qubit], part)
        total = total + coefficient * part
    return total


def dense(terms, n):
    total = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for coefficient, string in terms:
        matrix = np.ones((1, 1), dtype=complex)
        for qubit in range(n):
            matrix = np.kron(matrix, PAULI[string.get(qubit, "I")])
        total += coefficient * matrix
    return total


def evolution_operator(terms, n, duration):
    energies, vectors = np.linalg.eigh(dense(terms, n))
    return (vectors * np.exp(-1j * energies * duration)) @ vectors.conj().T


def evolve(terms, duration, psi):
    """exp(-i duration H) psi by its Taylor series, without a matrix of H. For systems that are too large for evolution_operator()."""
    n, columns = psi.ndim, np.arange(psi.size)
    rows = {}                                # the bits that a string flips -> the factors of all strings that flip the same ones
    for coefficient, string in terms:
        flipped, factor = 0, np.full(psi.size, coefficient, dtype=complex)
        for qubit, letter in string.items():
            bit = columns >> (n - 1 - qubit) & 1
            flipped |= (letter in "XY") << (n - 1 - qubit)
            factor = factor * {"X": np.ones(psi.size), "Y": 1j * (1 - 2 * bit), "Z": 1 - 2 * bit}[letter]
        rows[flipped] = rows.get(flipped, 0) + factor             # factor[k] = <k ^ flipped| string |k>
    size, vector = sum(abs(coefficient) for coefficient, _ in terms) * abs(duration), psi.reshape(-1)
    steps = max(1, int(np.ceil(size / 4)))
    for _ in range(steps):
        part, order = vector, 0
        while np.abs(part).max() > 1e-17:
            order += 1
            part = -1j * duration / steps / order * sum((factor * part)[columns ^ flipped] for flipped, factor in rows.items())
            vector = vector + part
    return vector.reshape(psi.shape)


def evolve_in_time(hamiltonians, shapes, jumps, duration, psi, steps_per_unit=600):
    """i d psi/dt = sum_k shapes[k](t) hamiltonians[k] psi, by the fourth-order Runge-Kutta method, piece by piece between the jumps."""
    vector, shape = psi.reshape(-1), psi.shape
    edges = [0.0] + sorted(jump for jump in jumps if 0 < jump < duration) + [duration]
    for start, end in zip(edges, edges[1:]):
        steps = max(20, int(np.ceil((end - start) * steps_per_unit)))
        h, inside = (end - start) / steps, (start + end) / 2

        def slope(time, v):
            time = min(max(time, start + 1e-12), end - 1e-12)
            return -1j * sum(shape_of_time(time, inside) * (matrix @ v) for shape_of_time, matrix in zip(shapes, hamiltonians))

        for step in range(steps):
            t = start + step * h
            a = slope(t, vector)
            b = slope(t + h / 2, vector + h / 2 * a)
            c = slope(t + h / 2, vector + h / 2 * b)
            d = slope(t + h, vector + h * c)
            vector = vector + h / 6 * (a + 2 * b + 2 * c + d)
    return vector.reshape(shape)


def mean(terms, psi):
    return float(np.vdot(psi, act_operator(terms, psi)).real)


# ---- problems that can be solved exactly on many qubits -----------------------------------------------------------------------------

def neighbours(rows, columns):
    """Pairs of neighbouring sites of a square lattice, whose site (row, column) has the number row * columns + column."""
    return [(a, b) for a in range(rows * columns) for b in range(a)
            if abs(a // columns - b // columns) + abs(a % columns - b % columns) == 1]


def hopping_chain(couplings, fields, bits, duration):
    """H = sum J_i (X_i X_{i+1} + Y_i Y_{i+1}) + sum h_i Z_i is a model of free fermions. Returns C_ij = <c_i^+ c_j>, where
    n_i = (1 - Z_i) / 2."""
    n = len(bits)
    h = np.diag(-2.0 * np.asarray(fields, dtype=float)).astype(complex)
    for i, J in enumerate(couplings):
        h[i, i + 1] = h[i + 1, i] = 2 * J
    energies, vectors = np.linalg.eigh(h)
    U = (vectors * np.exp(-1j * energies * duration)) @ vectors.conj().T
    return U.conj() @ np.diag(np.asarray(bits, dtype=float)) @ U.T


def spins_from_fermions(C, i, j):
    """<Z_i Z_j> for j > i, and <Z_i> for j = i, from the correlations of the fermions."""
    value = 1 - 2 * C[i, i].real
    return value if i == j else value - 2 * C[j, j].real + 4 * (C[i, i] * C[j, j] - abs(C[i, j]) ** 2).real


def few_flips(n, bonds, J, D, bits, duration, z_sites):
    """H = sum_bonds J (XX + YY) + D ZZ in the space with a fixed number of ones. <product of Z on z_sites>."""
    ones = [i for i in range(n) if bits[i]]
    states = list(combinations(range(n), len(ones)))
    index = {s: k for k, s in enumerate(states)}
    H = np.zeros((len(states), len(states)))
    for k, s in enumerate(states):
        occupied = set(s)
        for i, j in bonds:
            H[k, k] += D * (1 if (i in occupied) == (j in occupied) else -1)
            if (i in occupied) != (j in occupied):
                H[index[tuple(sorted(occupied ^ {i, j}))], k] += 2 * J
    energies, vectors = np.linalg.eigh(H)
    psi = vectors @ (np.exp(-1j * energies * duration) * vectors[index[tuple(ones)]])
    signs = np.array([(-1) ** sum(site in s for site in z_sites) for s in states])
    return float(np.sum(abs(psi) ** 2 * signs))


def clifford_value(gates, string, amplitudes):
    """<string> after Clifford gates [(matrix, qubits)], by carrying the Pauli string backwards through every gate."""
    sign, string = 1.0, dict(string)
    for matrix, qubits in reversed(gates):
        letters = [string.get(q, "I") for q in qubits]
        if all(letter == "I" for letter in letters):
            continue
        P = np.ones((1, 1))
        for letter in letters:
            P = np.kron(P, PAULI[letter])
        moved = matrix.conj().T @ P @ matrix
        for candidate in product("IXYZ", repeat=len(qubits)):
            Q = np.ones((1, 1))
            for letter in candidate:
                Q = np.kron(Q, PAULI[letter])
            weight = np.trace(Q @ moved).real / len(Q)
            if abs(weight) > 0.5:
                assert abs(abs(weight) - 1) < 1e-9
                sign *= round(weight)
                for q, letter in zip(qubits, candidate):
                    string.pop(q, None)
                    if letter != "I":
                        string[q] = letter
                break
    value = sign
    for q, letter in string.items():
        a = np.asarray(amplitudes[q], dtype=complex)
        a = a / np.linalg.norm(a)
        value *= np.vdot(a, PAULI[letter] @ a).real
    return float(value)


def ising_without_fields(couplings, duration, amplitudes, site):
    """<X> of one site for couplings Z Z between any two sites, given as a symmetric matrix. Every other site turns it by an angle of +-2 J t,
    with the probabilities of finding this other site up or down."""
    states = np.array(amplitudes) / np.linalg.norm(amplitudes, axis=1)[:, None]
    up, angles = abs(states[:, 0]) ** 2, 2 * np.delete(couplings[site], site) * duration
    turned = np.delete(up, site) * np.exp(-1j * angles) + np.delete(1 - up, site) * np.exp(1j * angles)
    return 2 * (states[site, 0] * states[site, 1].conj() * np.prod(turned)).real
