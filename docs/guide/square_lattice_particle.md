# One particle on a square lattice

A particle that is known to be on one site has no definite momentum, and therefore moves in all directions at once. Its probability does not spread like a drop of ink. A wave runs outwards with a sharp front, and it interferes with itself as soon as it returns from the walls. This program follows one particle on a square lattice of 7 by 7 sites.

- System: one particle on a lattice
- Lattice: square
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 49 sites
- Compared with: exact formula

## Model

The particle hops with amplitude $J$ between neighbouring sites:

$$
H = -J \sum_{\langle ij \rangle} \left( |i\rangle\langle j| + |j\rangle\langle i| \right)
$$

Every site becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without. Hopping between two sites is $(XX + YY)/2$. The lattice ends after seven sites in each direction, which makes it a box with walls.

## Observable

The measured value is the probability of finding the particle on the site $s$ at the time $t$:

$$
P_s(t) = \frac{1 - \langle Z_s \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SIDE, HOPPING = 7, 1.0
MIDDLE = SIDE // 2

lattice = pt.SquareLattice(SIDE, SIDE)
qubits = pt.Qubits(lattice)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z

hamiltonian = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in lattice.bonds)
one_particle = qubits.computational_basis_state(
    [int(site == lattice.site(MIDDLE, MIDDLE)) for site in range(SIDE ** 2)])


def probability(row, column, time):
    """Of finding the particle on this site."""
    evolution = pt.time_evolution(hamiltonian, time)
    occupation = (1 - z[row, column]) / 2
    return pt.expectation(occupation, one_particle, evolution).compute(target_error=1e-4)


def exact(row, column, time):
    """The standing waves of a box in both directions."""
    waves = np.arange(1, SIDE + 1) * np.pi / (SIDE + 1)

    def amplitude(place):
        shape = np.sin(waves * (MIDDLE + 1)) * np.sin(waves * (place + 1))
        return 2 / (SIDE + 1) * np.sum(shape * np.exp(2j * HOPPING * np.cos(waves) * time))

    return abs(amplitude(row) * amplitude(column)) ** 2


if __name__ == "__main__":
    print("time   site     PathTube    estimated error   exact")
    for time in (0.5, 1.0, 2.0, 4.0):
        for site in ((3, 3), (3, 4), (4, 4)):
            result = probability(*site, time)
            print(f"{time:.1f}    {site}   {result.value:.6f}    {result.estimated_error:.0e}"
                  f"             {exact(*site, time):.6f}")
```

## Output

Printed by this program in 1 s on a CPU.

```text
time   site     PathTube    estimated error   exact
0.5    (3, 3)   0.342876    5e-05             0.342842
0.5    (3, 4)   0.113411    4e-05             0.113385
0.5    (4, 4)   0.037554    8e-05             0.037499
1.0    (3, 3)   0.002529    3e-05             0.002511
1.0    (3, 4)   0.016700    4e-05             0.016676
1.0    (4, 4)   0.110789    4e-05             0.110763
2.0    (3, 3)   0.026911    7e-05             0.026959
2.0    (3, 4)   0.000373    9e-05             0.000441
2.0    (4, 4)   0.000007    3e-05             0.000007
4.0    (3, 3)   0.005703    4e-05             0.005728
4.0    (3, 4)   0.013880    4e-05             0.013905
4.0    (4, 4)   0.033780    4e-05             0.033755
```

## Why the result is right

The motions along the rows and along the columns are independent, so the probability is a product of two factors for a box in one dimension. Its waves are those of a string that is fixed at both ends:

$$
P(r, c, t) = \left| A_r(t) \, A_c(t) \right|^2, \qquad A_r(t) = \frac{2}{L + 1} \sum_{k=1}^{L} \sin\frac{\pi k m}{L + 1} \, \sin\frac{\pi k (r + 1)}{L + 1} \; e^{2iJt \cos \frac{\pi k}{L + 1}}
$$

Here $L = 7$, and $m = 4$ is the middle. The formula shares the Hamiltonian with the program, and neither the qubits nor the time steps. All values agree with it to within the estimated error.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Start in a corner

From a corner the wave can run in two directions only. The number $m$ in the formula changes with the start.

```diff
-MIDDLE = SIDE // 2
+MIDDLE = 0

-        for site in ((3, 3), (3, 4), (4, 4)):
+        for site in ((0, 0), (3, 3), (6, 6)):
```

Output (2 s):

```text
time   site     PathTube    estimated error   exact
0.5    (0, 0)   0.600023    8e-05             0.599971
0.5    (3, 3)   0.000000    6e-08             0.000000
0.5    (6, 6)   0.000000    1e-15             0.000000
1.0    (0, 0)   0.110652    3e-05             0.110630
1.0    (3, 3)   0.000345    6e-06             0.000342
1.0    (6, 6)   0.000000    2e-12             0.000000
2.0    (0, 0)   0.000001    3e-05             0.000001
2.0    (3, 3)   0.099929    3e-05             0.099914
2.0    (6, 6)   0.000009    2e-06             0.000011
4.0    (0, 0)   0.000012    2e-05             0.000013
4.0    (3, 3)   0.000322    5e-05             0.000325
4.0    (6, 6)   0.510413    4e-05             0.510442
```

### A wall with a gap

Sites with a high energy keep the particle out. Here they fill the fifth column except for one opening, and the particle reaches the last columns only through this gap. The exact column still shows the empty box.

```diff
-hamiltonian = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in lattice.bonds)
+hamiltonian = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in lattice.bonds)
+hamiltonian += 20 * HOPPING * sum((1 - z[row, 4]) / 2 for row in range(SIDE) if row != 3)

-        for site in ((3, 3), (3, 4), (4, 4)):
+        for site in ((3, 3), (3, 6), (0, 6)):
```

Output (5 s):

```text
time   site     PathTube    estimated error   exact
0.5    (3, 3)   0.324745    7e-06             0.342842
0.5    (3, 6)   0.000303    3e-07             0.000230
0.5    (0, 6)   0.000000    1e-10             0.000000
1.0    (3, 3)   0.014539    9e-06             0.002511
1.0    (3, 6)   0.007418    7e-07             0.000927
1.0    (0, 6)   0.000025    8e-08             0.000342
2.0    (3, 3)   0.003834    8e-07             0.026959
2.0    (3, 6)   0.000617    7e-06             0.051900
2.0    (0, 6)   0.011578    4e-06             0.099914
4.0    (3, 3)   0.011430    2e-06             0.005728
4.0    (3, 6)   0.000434    2e-06             0.001364
4.0    (0, 6)   0.001310    6e-06             0.000325
```

### A triangular lattice

On another lattice only the neighbours change. The formula holds on a square lattice only, so the exact column shows nan.

```diff
-lattice = pt.SquareLattice(SIDE, SIDE)
+lattice = pt.TriangularLattice(SIDE, SIDE)

-    return abs(amplitude(row) * amplitude(column)) ** 2
+    return float("nan")
```

Output (3 s):

```text
time   site     PathTube    estimated error   exact
0.5    (3, 3)   0.227088    3e-05             nan
0.5    (3, 4)   0.085181    6e-05             nan
0.5    (4, 4)   0.085195    6e-05             nan
1.0    (3, 3)   0.151559    6e-05             nan
1.0    (3, 4)   0.008854    2e-05             nan
1.0    (4, 4)   0.008895    4e-05             nan
2.0    (3, 3)   0.041587    4e-05             nan
2.0    (3, 4)   0.030957    8e-05             nan
2.0    (4, 4)   0.023355    4e-05             nan
4.0    (3, 3)   0.024288    9e-05             nan
4.0    (3, 4)   0.016246    3e-05             nan
4.0    (4, 4)   0.005472    9e-05             nan
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
