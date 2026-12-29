# /// script
# dependencies = ["pathtube"]
# ///
"""A system of many interacting particles usually forgets how it started and comes to thermal equilibrium. Disorder can prevent this, even with interactions.
In 2015 cold atoms showed it for the first time: they began on every second site of a lattice, and the difference between even and odd sites did not
disappear. This program follows five interacting fermions with spin on ten sites."""
from itertools import combinations

import numpy as np
import pathtube as pt

SITES, RATIO = 10, 532 / 738
UP, DOWN = (0, 4, 8), (2, 6)                            # the first arrangement of the atoms
TIMES = (1, 5, 10, 20)

legs = [(i + leg, i + 1 + leg) for leg in (0, SITES) for i in range(SITES - 1)]
rungs = [(i, i + SITES) for i in range(SITES)]
qubits = pt.Qubits(pt.Lattice(legs + rungs))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
atoms = [(1 - z[site]) / 2 for site in range(2 * SITES)]


def hamiltonian(depth, repulsion):
    hopping = -sum(x[i] * x[j] + y[i] * y[j] for i, j in legs) / 2
    disorder = depth * sum(np.cos(2 * np.pi * RATIO * i) * (atoms[i] + atoms[j]) for i, j in rungs)
    return hopping + disorder + repulsion * sum(atoms[i] * atoms[j] for i, j in rungs)


def imbalance(depth, repulsion):
    """Its values at all times, in steps of 1/40."""
    start = qubits.computational_basis_state([int(site in UP) for site in range(SITES)]
                                             + [int(site in DOWN) for site in range(SITES)])
    difference = sum((-1) ** i * (atoms[i] + atoms[j]) for i, j in rungs) / len(UP + DOWN)
    evolution = pt.time_evolution(hamiltonian(depth, repulsion), max(TIMES), time_step=1 / 40)
    return pt.expectation(difference, start, evolution).time_series(target_error=0.01)


def one_kind(depth, start):
    """Matrix, occupied sites and first arrangement for the atoms in one spin state."""
    arrangements = list(combinations(range(SITES), len(start)))
    matrix = np.zeros((len(arrangements), len(arrangements)))
    for column, sites in enumerate(arrangements):
        matrix[column, column] = depth * sum(np.cos(2 * np.pi * RATIO * i) for i in sites)
        for old in sites:
            new = tuple(sorted(set(sites) - {old} | {old + 1}))
            if new in arrangements and len(new) == len(sites):
                matrix[arrangements.index(new), column] = matrix[column, arrangements.index(new)] = -1
    occupied = np.array([[site in sites for site in range(SITES)] for sites in arrangements], float)
    return matrix, occupied, arrangements.index(start)


def exact(depth, repulsion):
    """The same with fermions, from a matrix for all arrangements of the five atoms."""
    first, first_sites, first_start = one_kind(depth, UP)
    second, second_sites, second_start = one_kind(depth, DOWN)
    matrix = np.kron(first, np.eye(len(second))) + np.kron(np.eye(len(first)), second)
    matrix += repulsion * np.diag((first_sites @ second_sites.T).ravel())
    levels, waves = np.linalg.eigh(matrix)
    sign = (-1.0) ** np.arange(SITES)
    difference = np.add.outer(first_sites @ sign, second_sites @ sign).ravel() / len(UP + DOWN)
    start = waves[first_start * len(second) + second_start]
    return [np.abs(waves @ (np.exp(-1j * levels * time) * start)) ** 2 @ difference for time in TIMES]


if __name__ == "__main__":
    print("depth   repulsion   time   imbalance   estimated error   exact")
    for depth, repulsion in ((0.0, 4.0), (6.0, 0.0), (6.0, 4.0)):
        series = imbalance(depth, repulsion)
        for time, reference in zip(TIMES, exact(depth, repulsion)):
            step = round(40 * time)
            print(f"{depth:.0f} J     {repulsion:.0f} J         {time:2d}/J   "
                  f"{series.values[step]:+.4f}     {series.estimated_errors[step]:.4f}"
                  f"            {reference:+.4f}")
