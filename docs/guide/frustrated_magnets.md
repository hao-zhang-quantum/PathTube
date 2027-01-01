# Frustrated magnets

Neighbouring spins of an antiferromagnet prefer opposite directions, which is possible for two spins but not for the three spins of a triangle. Classical spins choose angles of 120 degrees. Quantum fluctuations weaken this order, and on the kagome lattice the spins may never order at all. This program starts with the classical arrangement on a kagome and on a triangular lattice and computes how fast it is lost.

- System: interacting spins
- Lattice: kagome and triangular
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 108 spins
- Compared with: separate NumPy program

## Model

The spins interact with their nearest neighbours in the same way in all directions:

$$
H = J \sum_{\langle ij \rangle} \mathbf{S}_i \cdot \mathbf{S}_j = \frac{J}{4} \sum_{\langle ij \rangle} \left( X_i X_j + Y_i Y_j + Z_i Z_j \right)
$$

At the start, spin $i$ points along the angle $\alpha_i$ in the xz plane, and the three angles in every triangle are 0, 120 and 240 degrees.

Each spin has four neighbours on the kagome lattice and six on the triangular lattice.

## Observable

The order that is left at the time $t$ is the component of a spin along its first direction. It is 1 at the start:

$$
m_i(t) = \cos \alpha_i \, \langle Z_i \rangle + \sin \alpha_i \, \langle X_i \rangle
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
from math import cos, pi, sin

import pathtube as pt


def problem(lattice, third, time):
    """The order in the middle. `third` gives the place of a site in its triangle: 0, 1 or 2."""
    qubits, middle = pt.Qubits(lattice), lattice.center
    x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
    angles = [2 * pi / 3 * third(*lattice.position(site)) for site in range(len(lattice))]

    hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in lattice.bonds) / 4
    start = qubits.product_state([[cos(angle / 2), sin(angle / 2)] for angle in angles])
    order = cos(angles[middle]) * z[middle] + sin(angles[middle]) * x[middle]
    return pt.expectation(order, start, pt.time_evolution(hamiltonian, time))


def kagome(time):
    return problem(pt.KagomeLattice(6, 6), lambda row, column, corner: corner, time)


def triangular(time):
    return problem(pt.TriangularLattice(9, 9),
                   lambda row, column: (column + 2 * (row % 2)) % 3, time)


if __name__ == "__main__":
    print("time    kagome                triangular")
    for time in (0.25, 0.5, 0.75):
        first, second = (lattice(time).compute(target_error=0.01) for lattice in (kagome, triangular))
        print(f"{time:.2f}    {first.value:.4f} ± {first.estimated_error:.4f}       "
              f"{second.value:.4f} ± {second.estimated_error:.4f}")
```

## Output

Printed by this program in 37 s on a CPU.

```text
time    kagome                triangular
0.25    0.9321 ± 0.0001       0.9013 ± 0.0022
0.50    0.7551 ± 0.0009       0.6657 ± 0.0087
0.75    0.5319 ± 0.0055       0.4207 ± 0.0071
```

## Why the result is right

There is no formula for these magnets. The reference is a separate NumPy program that solves a part of the lattice exactly: the 19 spins closest to the middle. It uses that $\mathbf{S}_i \cdot \mathbf{S}_j$ exchanges two spins, up to a constant, and thus needs neither Pauli matrices nor gates. At short times a cluster of this size cannot be told from the infinite lattice. At $t = 0.5$ it differs from PathTube by 0.0003 on the kagome and by 0.006 on the triangular lattice, which is less than the estimated errors.

The reference shares the Hamiltonian and the initial state with PathTube. It also is a finite cluster, like the windows that PathTube chooses for this problem, but it has another shape. The program is the last part of [the source of this page](https://github.com/hao-zhang-quantum/PathTube/blob/main/guide/examples/frustrated_magnets.py).

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### The Néel state on a square lattice

Without triangles, all neighbours can be opposite. On a square lattice with four neighbours per spin, the Néel order is lost at a different speed than the order of the kagome lattice. The second column is the square lattice now.

```diff
-def triangular(time):
-    return problem(pt.TriangularLattice(9, 9),
-                   lambda row, column: (column + 2 * (row % 2)) % 3, time)
+def triangular(time):
+    return problem(pt.SquareLattice(9, 9), lambda row, column: 1.5 * ((row + column) % 2), time)

-    print("time    kagome                triangular")
+    print("time    kagome                square")
```

Output (3 s):

```text
time    kagome                square
0.25    0.9321 ± 0.0001       0.8838 ± 0.0037
0.50    0.7551 ± 0.0009       0.6193 ± 0.0064
0.75    0.5319 ± 0.0055       0.3546 ± 0.0066
```

### Easy-plane magnets

In many materials the coupling differs between the directions. Here the couplings within the plane of the spins remain, and the third one is switched off.

```diff
-    hamiltonian = sum(x[i] * x[j] + y[i] * y[j] + z[i] * z[j] for i, j in lattice.bonds) / 4
+    hamiltonian = sum(x[i] * x[j] + z[i] * z[j] for i, j in lattice.bonds) / 4
```

Output (3 s):

```text
time    kagome                triangular
0.25    0.9923 ± 0.0000       0.9885 ± 0.0008
0.50    0.9699 ± 0.0005       0.9566 ± 0.0100
0.75    0.9351 ± 0.0023       0.9101 ± 0.0074
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
