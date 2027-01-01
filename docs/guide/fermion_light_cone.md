# Light cone of interacting fermions

Fermions fill every second site of a chain and are then allowed to hop. Their densities become correlated, and the correlations spread at a finite speed, even though quantum mechanics has no speed of light built in. This program computes the correlation of two sites at any distance, with or without a repulsion between neighbours.

- System: fermions in one dimension
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: correlation
- Size: 40 sites
- Compared with: exact formula

## Model

Spinless fermions hop with amplitude $J$ and repel each other on neighbouring sites:

$$
H = -J \sum_i \left( c^\dagger_i c_{i+1} + \mathrm{h.c.} \right) + V \sum_i \left( n_i - \frac{1}{2} \right) \left( n_{i+1} - \frac{1}{2} \right)
$$

The Jordan-Wigner transformation turns them into qubits. On an open chain with nearest-neighbour hopping its signs cancel, so that a filled site is $|1\rangle$, the density is $n = (1 - Z)/2$, hopping is $(XX + YY)/2$, and the repulsion is $V ZZ/4$. The state with every second site filled is the Néel state.

## Observable

The measured value is the connected correlation of the densities on two sites at the distance $d$:

$$
C(d, t) = \langle n_i n_{i+d} \rangle - \langle n_i \rangle \langle n_{i+d} \rangle = \frac{\langle Z_i Z_{i+d} \rangle - \langle Z_i \rangle \langle Z_{i+d} \rangle}{4}
$$

Without repulsion, the fastest fermions move with velocity $2J$, and two of them that start at the same place in opposite directions correlate sites up to $d = 4Jt$. With repulsion the velocity is a different one.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
MIDDLE = SITES // 2

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z


def hamiltonian(repulsion):
    return sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]
               for i, j in qubits.lattice.bonds)


def correlation(distance, time, repulsion):
    """C(d, t) and its estimated error."""
    evolution = pt.time_evolution(hamiltonian(repulsion), time)
    first, second = z[MIDDLE], z[MIDDLE + distance]
    pair, one, two = (
        pt.expectation(observable, qubits.neel_state(), evolution).compute(target_error=0.002)
        for observable in (first * second, first, second))
    value = pair.value - one.value * two.value
    error = (pair.estimated_error + abs(two.value) * one.estimated_error
             + abs(one.value) * two.estimated_error)
    return value / 4, error / 4


def exact(distance, time):
    """Without repulsion, -J_d(4 J t)^2 / 4 with the Bessel function J_d, on an infinite chain."""
    angles = 2 * np.pi * np.arange(200) / 200
    bessel = np.mean(np.cos(distance * angles - 4 * HOPPING * time * np.sin(angles)))
    return -bessel ** 2 / 4


if __name__ == "__main__":
    print(f"J t = {HOPPING * TIME:g}")
    print(f"distance   V = 0                exact       V = {REPULSION / HOPPING:g} J")
    for distance in range(1, FARTHEST + 1):
        free, free_error = correlation(distance, TIME, repulsion=0.0)
        value, error = correlation(distance, TIME, REPULSION)
        print(f"{distance}         {free:+.4f} ± {free_error:.4f}   {exact(distance, TIME):+.4f}   "
              f"{value:+.4f} ± {error:.4f}")
```

## Output

Printed by this program in 11 s on a CPU.

```text
J t = 1
distance   V = 0                exact       V = 2 J
1         -0.0011 ± 0.0005   -0.0011   -0.0796 ± 0.0003
2         -0.0332 ± 0.0005   -0.0331   +0.0184 ± 0.0002
3         -0.0462 ± 0.0004   -0.0463   -0.0291 ± 0.0003
4         -0.0198 ± 0.0005   -0.0198   -0.0187 ± 0.0001
5         -0.0043 ± 0.0004   -0.0044   -0.0088 ± 0.0003
6         -0.0006 ± 0.0004   -0.0006   -0.0024 ± 0.0004
7         -0.0001 ± 0.0005   -0.0001   -0.0005 ± 0.0002
```

## Why the result is right

Without repulsion the fermions are free, and the exact column follows from Wick's theorem:

$$
C(d, t) = -\frac{1}{4} J_d(4Jt)^2
$$

Here $J_d$ is a Bessel function. The formula shares the Hamiltonian with the program, but not the qubits, and not the windows, which are the short pieces of the chain that PathTube solves exactly. All values agree to within the estimated error.

With repulsion no closed formula is known for this correlation. The reference is then a shorter chain that is solved exactly: a separate NumPy program follows all 705,432 ways to place 11 fermions on 22 sites. At $V = 2J$ and $Jt = 1$ it gives the same correlations at all distances up to 8, to within the estimated error. It is the last part of [the source of this page](https://github.com/hao-zhang-quantum/PathTube/blob/main/guide/examples/fermion_light_cone.py).

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Attraction

The correlations do not change when $V$ changes its sign. The state, the Hamiltonian and the densities are real, so an evolution backwards in time gives the same densities, and a change of sign on every second site turns $-H(V)$ into $H(-V)$. The output shows it to all four digits.

```diff
-SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
+SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, -2.0, 1.0, 7
```

Output (11 s):

```text
J t = 1
distance   V = 0                exact       V = -2 J
1         -0.0011 ± 0.0005   -0.0011   -0.0796 ± 0.0004
2         -0.0332 ± 0.0005   -0.0331   +0.0184 ± 0.0002
3         -0.0462 ± 0.0004   -0.0463   -0.0291 ± 0.0004
4         -0.0198 ± 0.0005   -0.0198   -0.0187 ± 0.0003
5         -0.0043 ± 0.0004   -0.0044   -0.0088 ± 0.0004
6         -0.0006 ± 0.0004   -0.0006   -0.0024 ± 0.0004
7         -0.0001 ± 0.0005   -0.0001   -0.0005 ± 0.0003
```

### Second-neighbour repulsion

A Hamiltonian may have terms between any two qubits. Here second neighbours repel each other as well, with half the strength, $V/2$. This competes with the order that the first neighbours prefer.

```diff
-    return sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]
+    further = sum(repulsion / 8 * z[i] * z[i + 2] for i in range(SITES - 2))
+    return further + sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]
```

Output (13 s):

```text
J t = 1
distance   V = 0                exact       V = 2 J
1         -0.0011 ± 0.0005   -0.0011   -0.0119 ± 0.0003
2         -0.0332 ± 0.0005   -0.0331   -0.0319 ± 0.0003
3         -0.0462 ± 0.0004   -0.0463   -0.0362 ± 0.0005
4         -0.0198 ± 0.0005   -0.0198   -0.0157 ± 0.0001
5         -0.0043 ± 0.0004   -0.0044   -0.0067 ± 0.0003
6         -0.0006 ± 0.0004   -0.0006   -0.0024 ± 0.0003
7         -0.0001 ± 0.0005   -0.0001   -0.0007 ± 0.0006
```

### Two dimensions

On a square lattice the same Hamiltonian describes bosons that cannot share a site. Fermions would need the Jordan-Wigner signs there, which this version of PathTube does not provide. The exact column shows nan, because the formula holds on a chain only.

```diff
-SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
-MIDDLE = SITES // 2
+ROWS, COLUMNS, HOPPING, REPULSION, TIME, FARTHEST = 6, 8, 1.0, 2.0, 0.2, 2
+MIDDLE = 2 * COLUMNS + 3

-qubits = pt.Qubits(pt.Chain(SITES))
+qubits = pt.Qubits(pt.SquareLattice(ROWS, COLUMNS))

-    return -bessel ** 2 / 4
+    return float("nan")
```

Output (13 s):

```text
J t = 0.2
distance   V = 0                exact       V = 2 J
1         -0.0301 ± 0.0005   +nan   -0.0287 ± 0.0005
2         -0.0013 ± 0.0005   +nan   -0.0006 ± 0.0008
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
