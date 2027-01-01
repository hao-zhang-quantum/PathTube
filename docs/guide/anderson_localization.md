# Anderson localization

A crystal with impurities can become an insulator, even if the electrons have more than enough energy to pass over every obstacle. The waves that are scattered at random places interfere, and the particle stays near the place where it started, as Anderson predicted in 1958. This program releases a particle in the middle of a chain with random site energies and computes how far it gets.

- System: one particle on a lattice
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: average over all sites
- Size: 61 sites
- Compared with: matrix diagonalization

## Model

The particle hops with amplitude $J$ between neighbours, and site $i$ has an energy $\varepsilon_i$ that is drawn at random between $-W/2$ and $W/2$:

$$
H = -J \sum_i \left( |i\rangle\langle i+1| + |i+1\rangle\langle i| \right) + \sum_i \varepsilon_i |i\rangle\langle i|
$$

Every site is one qubit, $|1\rangle$ with the particle and $|0\rangle$ without.

## Observable

The mean square distance from the site $i_0$, where the particle starts, is a sum over the occupations of all sites:

$$
\langle r^2 \rangle = \sum_i (i - i_0)^2 \, \langle n_i \rangle, \qquad n_i = \frac{1 - Z_i}{2}
$$

The width of the distribution is $\sqrt{\langle r^2 \rangle}$. Without disorder it is $\sqrt 2 \, Jt$ and grows until the particle reaches the ends of the chain.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, HOPPING, SEED = 61, 1.0, 4
START = SITES // 2

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
hopping = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in qubits.lattice.bonds)
one_particle = qubits.computational_basis_state(
    [int(site == START) for site in range(SITES)])
squared_distance = (np.arange(SITES) - START) ** 2


def energies(disorder):
    return disorder * (np.random.default_rng(SEED).random(SITES) - 0.5)


def width(disorder, time):
    """The width of the distribution and its estimated error."""
    potential = sum(energy * n for energy, n in zip(energies(disorder), occupation))
    spread = sum(int(square) * n for square, n in zip(squared_distance, occupation))
    evolution = pt.time_evolution(hopping + potential, time)
    result = pt.expectation(spread, one_particle, evolution).compute(target_error=0.01)
    return np.sqrt(result.value), result.estimated_error / (2 * np.sqrt(result.value))


def exact(disorder, time):
    """The same from the eigenvectors of a matrix with one row for every site."""
    neighbours = np.diag(np.ones(SITES - 1), 1)
    matrix = np.diag(energies(disorder)) - HOPPING * (neighbours + neighbours.T)
    levels, waves = np.linalg.eigh(matrix)
    amplitudes = waves @ (np.exp(-1j * levels * time) * waves[START])
    return np.sqrt(squared_distance @ abs(amplitudes) ** 2)


if __name__ == "__main__":
    print("disorder   time     width    estimated error   exact")
    for disorder in (0.0, 2.0, 5.0):
        for time in (5.0, 10.0):
            value, error = width(disorder, time)
            print(f"W = {disorder:g} J    {time:4.0f}/J   {value:7.4f}   {error:.4f}            "
                  f"{exact(disorder, time):7.4f}")
```

## Output

Printed by this program in 5 s on a CPU.

```text
disorder   time     width    estimated error   exact
W = 0 J       5/J    7.0709   0.0003             7.0711
W = 0 J      10/J   14.1420   0.0001            14.1421
W = 2 J       5/J    5.7592   0.0004             5.7595
W = 2 J      10/J    9.2248   0.0002             9.2249
W = 5 J       5/J    2.9630   0.0009             2.9636
W = 5 J      10/J    3.0632   0.0008             3.0636
```

## Why the result is right

One particle on 61 sites is a problem with 61 states, and NumPy finds all of them from a matrix. The exact column shares the random energies and the Hamiltonian with the program, but knows nothing about qubits, time steps or a selection of configurations. All values agree with it to within the estimated error. Without disorder they also agree with the width $\sqrt 2 \, Jt$ of an infinite chain.

In one dimension any disorder localizes all states, and weak disorder over a longer distance. The width at $W = 5J$ hardly changes between the two times, while the particle at $W = 2J$ is still on its way.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### A quasiperiodic potential

The disorder can be replaced by a wave whose period does not fit to the lattice. In this model of Aubry and André all states are extended for amplitudes below $2J$ and localized above, already in one dimension. The energies here run between $-W/2$ and $W/2$, so that the transition lies at $W = 4J$.

```diff
-    return disorder * (np.random.default_rng(SEED).random(SITES) - 0.5)
+    return disorder / 2 * np.cos(np.pi * (np.sqrt(5) - 1) * np.arange(SITES))

-    for disorder in (0.0, 2.0, 5.0):
+    for disorder in (2.0, 4.0, 8.0):
```

Output (3 s):

```text
disorder   time     width    estimated error   exact
W = 2 J       5/J    4.0904   0.0010             4.0908
W = 2 J      10/J    7.8874   0.0004             7.8876
W = 4 J       5/J    2.2070   0.0011             2.2075
W = 4 J      10/J    3.0911   0.0013             3.0904
W = 8 J       5/J    0.6139   0.0038             0.6164
W = 8 J      10/J    0.5118   0.0081             0.5156
```

### Average over disorder

One arrangement of energies may be special. The change averages the squared width over ten arrangements for each strength.

```diff
-            value, error = width(disorder, time)
-            print(f"W = {disorder:g} J    {time:4.0f}/J   {value:7.4f}   {error:.4f}            "
-                  f"{exact(disorder, time):7.4f}")
+            squares, errors, references = [], [], []
+            for SEED in range(10):
+                value, error = width(disorder, time)
+                squares.append(value ** 2)
+                errors.append(2 * value * error)
+                references.append(exact(disorder, time) ** 2)
+            value = np.sqrt(np.mean(squares))
+            error = np.mean(errors) / (2 * value)
+            print(f"W = {disorder:g} J    {time:4.0f}/J   {value:7.4f}   {error:.4f}            "
+                  f"{np.sqrt(np.mean(references)):7.4f}")
```

Output (50 s):

```text
disorder   time     width    estimated error   exact
W = 0 J       5/J    7.0709   0.0003             7.0711
W = 0 J      10/J   14.1420   0.0001            14.1421
W = 2 J       5/J    5.6973   0.0005             5.6977
W = 2 J      10/J    8.7506   0.0003             8.7508
W = 5 J       5/J    3.1073   0.0008             3.1078
W = 5 J      10/J    3.0639   0.0008             3.0639
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
