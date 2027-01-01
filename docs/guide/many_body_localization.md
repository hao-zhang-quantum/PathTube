# Many-body localization

A system of many interacting particles usually forgets how it started and comes to thermal equilibrium. Disorder can prevent this, even with interactions. In 2015 cold atoms showed it for the first time: they began on every second site of a lattice, and the difference between even and odd sites did not disappear. This program follows five interacting fermions with spin on ten sites.

- System: fermions in one dimension
- Lattice: ladder
- Evolution: constant Hamiltonian
- Observable: average over all sites
- Size: 20 qubits
- Compared with: matrix diagonalization
- Paper: [M. Schreiber et al., Observation of many-body localization of interacting fermions in a quasirandom optical lattice, Science 349, 842 (2015)](https://doi.org/10.1126/science.aaa7432)

## Model

The atoms have two spin states, hop between neighbouring sites and repel each other if both spin states are on the same site. A second lattice whose period does not fit to the first one plays the part of the disorder:

$$
H = -J \sum_{i, \sigma} \left( c^\dagger_{i\sigma} c_{i+1,\sigma} + \text{h.c.} \right) + \Delta \sum_{i, \sigma} \cos(2\pi\beta i) \, n_{i\sigma} + U \sum_i n_{i\uparrow} n_{i\downarrow}
$$

Here $\beta = 532/738$ is the ratio of the two wavelengths in the experiment.

In one dimension fermions become spins through the transformation of Jordan and Wigner. The two spin states form two chains of qubits, an atom is a qubit in $|1\rangle$, and the repulsion couples the two chains like the rungs of a ladder.

## Observable

The measured value is the imbalance between the atoms on even and on odd sites. There are five atoms:

$$
I = \frac{N_\text{even} - N_\text{odd}}{N_\text{even} + N_\text{odd}} = \frac{1}{5} \sum_i (-1)^i \left( \langle n_{i\uparrow} \rangle + \langle n_{i\downarrow} \rangle \right), \qquad n = \frac{1 - Z}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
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
```

## Output

Printed by this program in 20 s on a CPU.

```text
depth   repulsion   time   imbalance   estimated error   exact
0 J     4 J          1/J   -0.3274     0.0001            -0.3273
0 J     4 J          5/J   +0.0561     0.0002            +0.0561
0 J     4 J         10/J   +0.2035     0.0009            +0.2030
0 J     4 J         20/J   +0.0686     0.0020            +0.0675
6 J     0 J          1/J   +0.5091     0.0013            +0.5087
6 J     0 J          5/J   +0.7698     0.0013            +0.7693
6 J     0 J         10/J   +0.5606     0.0013            +0.5605
6 J     0 J         20/J   +0.5917     0.0022            +0.5914
6 J     4 J          1/J   +0.5096     0.0013            +0.5093
6 J     4 J          5/J   +0.7374     0.0013            +0.7370
6 J     4 J         10/J   +0.5682     0.0013            +0.5678
6 J     4 J         20/J   +0.6284     0.0019            +0.6282
```

## Why the result is right

The exact column describes the atoms as fermions, without qubits. Three atoms with spin up have 120 arrangements on ten sites and two with spin down have 45, so that all together are 5400, and NumPy diagonalizes the matrix between them. It shares the Hamiltonian with the program, but has no time step.

The paper reports for atoms without interactions that the imbalance remains if $\Delta$ is larger than about $2J$, which is the exact limit for one particle in this potential. Panel (b) shows how the imbalance grows in this region. A lattice of ten sites cannot give a sharp limit.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Without disorder

Atoms that do not repel each other and start on every second site of a long lattice follow a simple formula: the imbalance is the Bessel function $J_0(4Jt)$. The change prints it in the last column and measures the two sites in the middle, which hardly notice the ends of the lattice until about $Jt = 1$. At $Jt = 1.5$ the difference from the formula is 0.006.

```diff
-TIMES = (1, 5, 10, 20)
+TIMES = (0.25, 0.5, 1, 1.5)

-    difference = sum((-1) ** i * (atoms[i] + atoms[j]) for i, j in rungs) / len(UP + DOWN)
+    difference = atoms[4] + atoms[4 + SITES] - atoms[5] - atoms[5 + SITES]

-    for depth, repulsion in ((0.0, 4.0), (6.0, 0.0), (6.0, 4.0)):
+    for depth, repulsion in ((0.0, 0.0),):

-        for time, reference in zip(TIMES, exact(depth, repulsion)):
+        angles = np.linspace(0, np.pi, 1001)
+        bessel = [np.trapezoid(np.cos(4 * time * np.sin(angles)), angles) / np.pi for time in TIMES]
+        for time, reference in zip(TIMES, bessel):

-            print(f"{depth:.0f} J     {repulsion:.0f} J         {time:2d}/J   "
+            print(f"{depth:.0f} J     {repulsion:.0f} J       {time:.2f}/J   "
```

Output (less than 1 s):

```text
depth   repulsion   time   imbalance   estimated error   exact
0 J     0 J       0.25/J   +0.7652     0.0000            +0.7652
0 J     0 J       0.50/J   +0.2239     0.0001            +0.2239
0 J     0 J       1.00/J   -0.3969     0.0001            -0.3971
0 J     0 J       1.50/J   +0.1570     0.0001            +0.1506
```

### Random fields on a chain of spins

Most theoretical work uses the Heisenberg chain with random fields between $-W$ and $W$. This change starts it from the Néel state and prints the staggered magnetization, whose memory is lost for weak fields and kept for strong ones.

```diff
-def imbalance(depth, repulsion):
-    """Its values at all times, in steps of 1/40."""
-    start = qubits.computational_basis_state([int(site in UP) for site in range(SITES)]
-                                             + [int(site in DOWN) for site in range(SITES)])
-    difference = sum((-1) ** i * (atoms[i] + atoms[j]) for i, j in rungs) / len(UP + DOWN)
-    evolution = pt.time_evolution(hamiltonian(depth, repulsion), max(TIMES), time_step=1 / 40)
-    return pt.expectation(difference, start, evolution).time_series(target_error=0.01)
+def staggered(strength, spins=16):
+    qubits = pt.Qubits(pt.Chain(spins))
+    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
+    fields = np.random.default_rng(1).uniform(-strength, strength, spins)
+    chain = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in qubits.lattice.bonds) / 4
+    disorder = sum(h * s for h, s in zip(fields, z)) / 2
+    evolution = pt.time_evolution(chain + disorder, max(TIMES), time_step=1 / 40)
+    start = qubits.computational_basis_state([i % 2 for i in range(spins)])
+    difference = sum((-1) ** i * z[i] for i in range(spins)) / spins
+    return pt.expectation(difference, start, evolution).time_series(target_error=0.01)

-    print("depth   repulsion   time   imbalance   estimated error   exact")
-    for depth, repulsion in ((0.0, 4.0), (6.0, 0.0), (6.0, 4.0)):
-        series = imbalance(depth, repulsion)
-        for time, reference in zip(TIMES, exact(depth, repulsion)):
-            step = round(40 * time)
-            print(f"{depth:.0f} J     {repulsion:.0f} J         {time:2d}/J   "
-                  f"{series.values[step]:+.4f}     {series.estimated_errors[step]:.4f}"
-                  f"            {reference:+.4f}")
+    print("strength   time   staggered magnetization")
+    for strength in (0.5, 8.0):
+        values = staggered(strength).values
+        for time in TIMES:
+            print(f"{strength:.1f} J      {time:2d}/J   {values[40 * time]:+.4f}")
```

Output (2 s):

```text
strength   time   staggered magnetization
0.5 J       1/J   +0.3336
0.5 J       5/J   +0.0153
0.5 J      10/J   +0.0848
0.5 J      20/J   -0.0030
8.0 J       1/J   +0.8446
8.0 J       5/J   +0.8620
8.0 J      10/J   +0.8796
8.0 J      20/J   +0.8710
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
