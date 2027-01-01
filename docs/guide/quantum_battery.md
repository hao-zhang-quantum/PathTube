# Kicked quantum battery

A quantum battery stores energy in many qubits that are charged together. A paper of 2026 charges a ring of 104 qubits by kicks, gives an exact formula for the energy, and runs the circuit on a quantum processor. This program computes the energy of the same ring after each kick.

- System: qubits of a processor
- Lattice: ring
- Evolution: circuit
- Observable: single site
- Size: 104 qubits
- Compared with: exact formula
- Paper: [S. V. Romero, X. Chen, Y. Ban, Kicked-Ising Quantum Battery, Phys. Rev. Lett. 137, 050404 (2026)](https://doi.org/10.1103/j35s-xv5k)

## Model

One cycle couples all neighbours on the ring and then turns every qubit:

$$
U = \exp\left( -i b \sum_i X_i \right) \exp\left( -i J \sum_i Z_i Z_{i+1} \right)
$$

The paper writes the same model with X and Z exchanged.

## Observable

The energy of the battery is that of the turning field, and the battery is empty if all qubits are in the lowest state of $X$. All qubits of the ring are equivalent, so a single one gives the stored energy per qubit:

$$
\frac{E}{N} = \frac{1}{N} \sum_i \frac{1 + \langle X_i \rangle}{2} = \frac{1 + \langle X_0 \rangle}{2}
$$

It is 0 for the empty and 1 for the full battery.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

QUBITS = 104
KICK = -0.7
CYCLES = (1, 2, 3, 4, 8, 12)

ring = pt.Lattice([(i, (i + 1) % QUBITS) for i in range(QUBITS)])
qubits = pt.Qubits(ring)
empty = qubits.product_state([[1, -1]] * QUBITS)        # the lowest state of X on every qubit


def stored_energy(cycles, coupling):
    cycle = [pt.gates.rotation_zz(i, j, 2 * coupling) for i, j in ring.bonds]
    cycle += [pt.gates.rotation_x(i, 2 * KICK) for i in range(QUBITS)]
    energy = (1 + qubits.pauli_x[0]) / 2                # the same on every qubit
    return pt.expectation(energy, empty, pt.Circuit(cycles * cycle))


def exact(cycles, coupling):
    momenta = np.pi / QUBITS * np.arange(1, QUBITS, 2)
    cosine = (np.cos(2 * KICK) * np.cos(2 * coupling)
              + np.sin(2 * KICK) * np.sin(2 * coupling) * np.cos(momenta))
    angle = np.arccos(cosine)
    waves = np.sin(momenta) ** 2 * np.sin(cycles * angle) ** 2 / np.sin(angle) ** 2
    return np.sin(2 * coupling) ** 2 * np.mean(waves)


if __name__ == "__main__":
    print("cycles   qubits that matter   E/N at J = 0.5   exact")
    for cycles in CYCLES:
        problem = stored_energy(cycles, 0.5)
        needed = problem.simulation_plan().active_qubits
        print(f"{cycles:2d}       {needed:<20} {problem.compute().value:.6f}"
              f"         {exact(cycles, 0.5):.6f}")
```

## Output

Printed by this program in 2 s on a CPU.

```text
cycles   qubits that matter   E/N at J = 0.5   exact
 1       3                    0.354037         0.354037
 2       5                    0.255385         0.255385
 3       7                    0.227733         0.227733
 4       9                    0.232769         0.232769
 8       17                   0.239703         0.239703
12       25                   0.234190         0.234190
```

## Why the result is right

The exact column is the formula of the paper, which adds up the energies of 104 free fermions. It shares the definition of the circuit with PathTube and nothing else. In each cycle the energy of a qubit becomes dependent on one more neighbour on either side, so that 25 of the 104 qubits matter after twelve cycles, and PathTube follows their complete state. Its estimated error is 0 in this case.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### The self-dual point

At $J = \pi/4$ and $b = -\pi/4$ the circuit looks the same if space and time are exchanged. The battery then stores exactly one half of its capacity after each of the first 51 cycles. It is full after cycle 52, when the influence of a qubit has gone around the ring, and empty after 104 cycles.

```diff
-KICK = -0.7
+KICK = -np.pi / 4

-    print("cycles   qubits that matter   E/N at J = 0.5   exact")
+    print("cycles   qubits that matter   E/N at J = π/4   exact")

-        problem = stored_energy(cycles, 0.5)
+        problem = stored_energy(cycles, np.pi / 4)

-        print(f"{cycles:2d}       {needed:<20} {problem.compute().value:.6f}"
-              f"         {exact(cycles, 0.5):.6f}")
+        print(f"{cycles:2d}       {needed:<20} {problem.compute().value:.6f}"
+              f"         {exact(cycles, np.pi / 4):.6f}")
```

Output (2 s):

```text
cycles   qubits that matter   E/N at J = π/4   exact
 1       3                    0.500000         0.500000
 2       5                    0.500000         0.500000
 3       7                    0.500000         0.500000
 4       9                    0.500000         0.500000
 8       17                   0.500000         0.500000
12       25                   0.500000         0.500000
```

### Additional fields

A field along z on every qubit destroys the free fermions, and the formula does not apply any more. The program needs one more line.

```diff
-    energy = (1 + qubits.pauli_x[0]) / 2                # the same on every qubit
+    cycle += [pt.gates.rotation_z(i, 0.4) for i in range(QUBITS)]
+    energy = (1 + qubits.pauli_x[0]) / 2
```

Output (2 s):

```text
cycles   qubits that matter   E/N at J = 0.5   exact
 1       3                    0.365559         0.354037
 2       5                    0.298785         0.255385
 3       7                    0.314693         0.227733
 4       9                    0.346752         0.232769
 8       17                   0.325208         0.239703
12       25                   0.284896         0.234190
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
