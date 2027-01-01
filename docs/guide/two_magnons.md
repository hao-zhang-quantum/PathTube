# Two magnons and their bound state

A flipped spin in a ferromagnet does not stay where it is. It moves through the crystal as a wave, a magnon. Two flipped spins next to each other have a lower energy than two separate ones, so they attract each other, and a part of the wave remains together as a bound pair that moves more slowly. This program follows two magnons and computes the probability that they are still neighbours.

- System: interacting spins
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: correlation
- Size: 41 spins
- Compared with: matrix diagonalization

## Model

The spins form a ferromagnetic chain with an anisotropy $\Delta$:

$$
H = -J \sum_i \left( S^x_i S^x_{i+1} + S^y_i S^y_{i+1} + \Delta \, S^z_i S^z_{i+1} \right)
$$

The spin operators are half of the Pauli matrices, which gives the factor $1/4$ in the program. All spins point up except for two in the middle. The number of flipped spins does not change. The first two terms let each of them hop with amplitude $J/2$, and the last one attracts neighbours with the energy $J\Delta$.

## Observable

A spin is flipped with the probability $(1 - \langle Z_i \rangle)/2$, and the two flipped spins are neighbours with the probability

$$
P = \sum_i \frac{\langle (1 - Z_i)(1 - Z_{i+1}) \rangle}{4}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SPINS, COUPLING = 41, 1.0
FIRST = SPINS // 2                          # the flipped spins are FIRST and FIRST + 1

qubits = pt.Qubits(pt.Chain(SPINS))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
bonds = qubits.lattice.bonds
two_flipped = qubits.computational_basis_state(
    [int(spin in (FIRST, FIRST + 1)) for spin in range(SPINS)])


def hamiltonian(anisotropy):
    return -COUPLING / 4 * sum(x[i] * x[j] + y[i] * y[j] + anisotropy * z[i] * z[j] for i, j in bonds)


def together(anisotropy, time):
    """The probability that the flipped spins are neighbours."""
    neighbours = sum((1 - z[i]) * (1 - z[j]) for i, j in bonds) / 4
    evolution = pt.time_evolution(hamiltonian(anisotropy), time)
    return pt.expectation(neighbours, two_flipped, evolution).compute(target_error=1e-3)


def exact(anisotropy, time):
    """The same from a matrix with one row for every pair of places i < j."""
    pairs = [(i, j) for i in range(SPINS) for j in range(i + 1, SPINS)]
    number = {pair: row for row, pair in enumerate(pairs)}
    matrix = np.zeros((len(pairs), len(pairs)))
    for (i, j), row in number.items():
        # A bond with two unequal spins costs J Δ / 2
        unequal = sum((left in (i, j)) != (left + 1 in (i, j)) for left in range(SPINS - 1))
        matrix[row, row] = COUPLING * anisotropy * unequal / 2
        for moved in ((i + 1, j), (i, j + 1)):
            if moved in number:
                matrix[row, number[moved]] = matrix[number[moved], row] = -COUPLING / 2
    energies, vectors = np.linalg.eigh(matrix)
    state = vectors @ (np.exp(-1j * energies * time) * vectors[number[FIRST, FIRST + 1]])
    return sum(abs(state[row]) ** 2 for (i, j), row in number.items() if j == i + 1)


if __name__ == "__main__":
    print("anisotropy   time     together   estimated error   exact")
    for anisotropy in (0.0, 1.0, 2.0):
        for time in (2.0, 5.0, 10.0):
            result = together(anisotropy, time)
            print(f"Δ = {anisotropy:g}        {time:4.0f}/J   {result.value:.5f}    "
                  f"{result.estimated_error:.0e}             {exact(anisotropy, time):.5f}")
```

## Output

Printed by this program in 2 s on a CPU.

```text
anisotropy   time     together   estimated error   exact
Δ = 0           2/J   0.28002    3e-04             0.28020
Δ = 0           5/J   0.10907    4e-04             0.10928
Δ = 0          10/J   0.05376    9e-04             0.05421
Δ = 1           2/J   0.43490    5e-04             0.43526
Δ = 1           5/J   0.38707    3e-04             0.38724
Δ = 1          10/J   0.37952    4e-04             0.37975
Δ = 2           2/J   0.72885    4e-04             0.72903
Δ = 2           5/J   0.77682    7e-04             0.77713
Δ = 2          10/J   0.77337    4e-04             0.77363
```

## Why the result is right

Two flipped spins on 41 sites have 820 arrangements, and NumPy diagonalizes the matrix. It shares the Hamiltonian with the program, but not the qubits or the time steps. All nine values agree with it to within the estimated error.

A limit is known in closed form. Two magnons with total momentum $K$ have a bound state if $|\cos(K/2)| < \Delta$, and the pair at the beginning overlaps with it with the weight $1 - \cos^2(K/2)/\Delta^2$. In an infinite chain only the bound part stays together, which leaves

$$
P(t \to \infty) = \int \frac{dK}{2\pi} \left( 1 - \frac{\cos^2(K/2)}{\Delta^2} \right)^2 = 1 - \frac{1}{\Delta^2} + \frac{3}{8 \Delta^4} \qquad (\Delta \ge 1)
$$

This is $3/8$ at $\Delta = 1$ and 0.773 at $\Delta = 2$. In 2013 an experiment with cold atoms observed the bound pairs at $\Delta \approx 1$ and their slower motion.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Two dimensions

On a square lattice the same Hamiltonian keeps the pair together with other probabilities, because every spin has four neighbours. The matrix is built from the places on a chain, so the exact column shows nan.

```diff
-SPINS, COUPLING = 41, 1.0
-FIRST = SPINS // 2                          # the flipped spins are FIRST and FIRST + 1
+SPINS, COUPLING = 49, 1.0
+FIRST = 3 * 7 + 3                           # the flipped spins are FIRST and FIRST + 1

-qubits = pt.Qubits(pt.Chain(SPINS))
+qubits = pt.Qubits(pt.SquareLattice(7, 7))

-    return sum(abs(state[row]) ** 2 for (i, j), row in number.items() if j == i + 1)
+    return float("nan")

-        for time in (2.0, 5.0, 10.0):
+        for time in (1.0, 2.0, 5.0):
```

Output (3 s):

```text
anisotropy   time     together   estimated error   exact
Δ = 0           1/J   0.35062    6e-04             nan
Δ = 0           2/J   0.12029    4e-04             nan
Δ = 0           5/J   0.07089    4e-04             nan
Δ = 1           1/J   0.39508    5e-04             nan
Δ = 1           2/J   0.22676    5e-04             nan
Δ = 1           5/J   0.16014    4e-04             nan
Δ = 2           1/J   0.51263    7e-04             nan
Δ = 2           2/J   0.46734    6e-04             nan
Δ = 2           5/J   0.37114    1e-03             nan
```

### Three magnons

A third flipped spin joins the pair. The sum over bonds now counts two pairs of neighbours at the beginning, and an attraction that is strong enough keeps all three together. The exact column is for two.

```diff
-    [int(spin in (FIRST, FIRST + 1)) for spin in range(SPINS)])
+    [int(spin in (FIRST - 1, FIRST, FIRST + 1)) for spin in range(SPINS)])
```

Output (2 s):

```text
anisotropy   time     together   estimated error   exact
Δ = 0           2/J   0.84408    1e-04             0.28020
Δ = 0           5/J   0.30967    5e-04             0.10928
Δ = 0          10/J   0.15263    5e-04             0.05421
Δ = 1           2/J   1.12038    5e-04             0.43526
Δ = 1           5/J   0.86719    1e-03             0.38724
Δ = 1          10/J   0.77977    6e-04             0.37975
Δ = 2           2/J   1.62690    7e-04             0.72903
Δ = 2           5/J   1.76134    8e-04             0.77713
Δ = 2          10/J   1.69121    4e-04             0.77363
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
