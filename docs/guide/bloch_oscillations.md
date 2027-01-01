# Bloch oscillations

A constant force does not carry an electron through a perfect crystal. The electron spreads over a few sites, turns around, and is back where it started after one period. This program computes the probability of finding it on each site, for one electron on a chain of 41 sites.

- System: one particle on a lattice
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 41 sites
- Compared with: exact formula

## Model

The electron hops between neighbouring sites with amplitude $J$, and the force $F$ adds an energy that grows linearly along the chain:

$$
H = -J \sum_n \left( c^\dagger_n c_{n+1} + \mathrm{h.c.} \right) + F \sum_n n \, c^\dagger_n c_n
$$

The lattice spacing, the charge and $\hbar$ are 1. The period is $T = 2\pi / F$.

Every site becomes one qubit, $|1\rangle$ with the electron and $|0\rangle$ without. Hopping between two sites is $(XX + YY)/2$. The number of electrons does not change, so PathTube follows 41 configurations and not $2^{41}$.

## Observable

The measured value is the probability of finding the electron on the site $n$ at the time $t$:

$$
P_n(t) = \langle c^\dagger_n c_n \rangle = \frac{1 - \langle Z_n \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, HOPPING, FORCE = 41, 1.0, 1.0
START = SITES // 2
PERIOD = 2 * np.pi / FORCE

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]

hopping = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in qubits.lattice.bonds)
force = FORCE * sum((site - START) * occupation[site] for site in range(SITES))
one_electron = qubits.computational_basis_state(
    [int(site == START) for site in range(SITES)])


def probability(site, time):
    """Of finding the electron on this site."""
    evolution = pt.time_evolution(hopping + force, time)
    return pt.expectation(occupation[site], one_electron, evolution).compute(target_error=1e-4)


def exact(site, time):
    """The square of the Bessel function J_n(4 J/F sin(F t / 2)), n sites from the start."""
    angles = 2 * np.pi * np.arange(200) / 200
    argument = 4 * HOPPING / FORCE * np.sin(FORCE * time / 2)
    return np.mean(np.cos((site - START) * angles - argument * np.sin(angles))) ** 2


if __name__ == "__main__":
    print("time   site    PathTube   estimated error   exact")
    for fraction in (0.25, 0.5, 1.0):
        for distance in (0, 2, 4):
            site, time = START + distance, fraction * PERIOD
            result = probability(site, time)
            print(f"{fraction:.2f} T  {distance:+d}   {result.value:9.6f}   "
                  f"{result.estimated_error:.0e}            {exact(site, time):9.6f}")
```

## Output

Printed by this program in 5 s on a CPU.

```text
time   site    PathTube   estimated error   exact
0.25 T  +0    0.038625   9e-06             0.038631
0.25 T  +2    0.229946   5e-06             0.229947
0.25 T  +4    0.012124   2e-06             0.012126
0.50 T  +0    0.157732   7e-06             0.157728
0.50 T  +2    0.132598   1e-05             0.132589
0.50 T  +4    0.079029   6e-06             0.079034
1.00 T  +0    1.000000   2e-05             1.000000
1.00 T  +2    0.000000   5e-06             0.000000
1.00 T  +4    0.000000   3e-06             0.000000
```

## Why the result is right

The last column is the textbook solution on an infinite chain, with the Bessel function $J_n$ for a site that is $n$ sites from the start:

$$
P_n(t) = J_n^2 \left( \frac{4J}{F} \sin \frac{Ft}{2} \right)
$$

It shares the Hamiltonian with the program and nothing else: no qubits, no time steps, no truncation. All nine values agree with it to within the estimated error.

The formula also says when the chain is long enough. The electron never gets much further than $4J/F$ sites from its start, and the ends of this chain are 20 sites away.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Stronger force

Doubling the force halves both the period and the distance that the electron covers.

```diff
-SITES, HOPPING, FORCE = 41, 1.0, 1.0
+SITES, HOPPING, FORCE = 41, 1.0, 2.0
```

Output (5 s):

```text
time   site    PathTube   estimated error   exact
0.25 T  +0    0.312639   1e-05             0.312631
0.25 T  +2    0.044457   2e-06             0.044459
0.25 T  +4    0.000089   1e-08             0.000089
0.50 T  +0    0.050132   1e-05             0.050127
0.50 T  +2    0.124489   5e-06             0.124492
0.50 T  +4    0.001156   1e-07             0.001156
1.00 T  +0    1.000000   1e-05             1.000000
1.00 T  +2    0.000000   3e-06             0.000000
1.00 T  +4    0.000000   3e-08             0.000000
```

### Disorder in place of the force

Random energies on the sites keep the electron near its start as well, which is known as Anderson localization. In place of the formula, the exact column now uses the matrix of the Hamiltonian on 41 sites, which works for one particle in any potential.

```diff
-force = FORCE * sum((site - START) * occupation[site] for site in range(SITES))
+energies = np.random.default_rng(1).uniform(-3, 3, SITES)
+force = sum(energies[site] * occupation[site] for site in range(SITES))

-    """The square of the Bessel function J_n(4 J/F sin(F t / 2)), n sites from the start."""
-    angles = 2 * np.pi * np.arange(200) / 200
-    argument = 4 * HOPPING / FORCE * np.sin(FORCE * time / 2)
-    return np.mean(np.cos((site - START) * angles - argument * np.sin(angles))) ** 2
+    """From the eigenvectors of the Hamiltonian of one particle."""
+    hops = np.eye(SITES, k=1) + np.eye(SITES, k=-1)
+    levels, waves = np.linalg.eigh(np.diag(energies) - HOPPING * hops)
+    return abs(waves[site] @ (np.exp(-1j * levels * time) * waves[START])) ** 2
```

Output (3 s):

```text
time   site    PathTube   estimated error   exact
0.25 T  +0    0.685731   7e-05             0.685693
0.25 T  +2    0.102207   9e-05             0.102149
0.25 T  +4    0.007481   6e-05             0.007444
0.50 T  +0    0.672795   4e-05             0.672766
0.50 T  +2    0.000507   5e-05             0.000505
0.50 T  +4    0.005394   4e-05             0.005382
1.00 T  +0    0.718728   1e-04             0.718664
1.00 T  +2    0.008006   6e-05             0.008021
1.00 T  +4    0.006069   3e-05             0.006078
```

### Whole curve from one calculation

`time_series` returns the value after every time step, together with its estimated error.

```diff
-if __name__ == "__main__":
+if __name__ == "__main__":
+    evolution = pt.time_evolution(hopping + force, PERIOD, time_step=PERIOD / 200)
+    series = pt.expectation(occupation[START], one_electron, evolution).time_series()
+    for time, value, error in list(zip(series.times, series.values, series.estimated_errors))[::25]:
+        print(f"{time / PERIOD:.3f} T   {value:.4f} ± {error:.4f}")
+    print()
```

Output (5 s):

```text
0.000 T   1.0000 ± 0.0000
0.125 T   0.2448 ± 0.0002
0.250 T   0.0386 ± 0.0002
0.375 T   0.1592 ± 0.0002
0.500 T   0.1578 ± 0.0002
0.625 T   0.1592 ± 0.0002
0.750 T   0.0386 ± 0.0002
0.875 T   0.2448 ± 0.0002
1.000 T   1.0000 ± 0.0002

time   site    PathTube   estimated error   exact
0.25 T  +0    0.038625   9e-06             0.038631
0.25 T  +2    0.229946   5e-06             0.229947
0.25 T  +4    0.012124   2e-06             0.012126
0.50 T  +0    0.157732   7e-06             0.157728
0.50 T  +2    0.132598   1e-05             0.132589
0.50 T  +4    0.079029   6e-06             0.079034
1.00 T  +0    1.000000   2e-05             1.000000
1.00 T  +2    0.000000   5e-06             0.000000
1.00 T  +4    0.000000   3e-06             0.000000
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
