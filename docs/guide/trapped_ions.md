# Long-range interacting ions

If only neighbours interact, a signal travels through a quantum system with a limited speed, much like light. Ions in a trap interact over long distances, and in 2014 two experiments followed how correlations spread there. This program computes the correlations in a chain of 11 ions with the four power laws of one of these experiments.

- System: trapped ions
- Lattice: all pairs
- Evolution: constant Hamiltonian
- Observable: correlation
- Size: 11 ions
- Compared with: exact formula
- Paper: [P. Richerme et al., Non-local propagation of correlations in quantum systems with long-range interactions, Nature 511, 198 (2014)](https://doi.org/10.1038/nature13450)

## Model

Lasers couple all ions to each other. The coupling decreases with the distance as a power $\alpha$, which the experiment can choose:

$$
H = \sum_{i<j} J_{ij} X_i X_j, \qquad J_{ij} = \frac{J}{|i-j|^\alpha}
$$

All ions start in the lower state $|1\rangle$ along z.

## Observable

The measured value is the connected correlation of two ions. It is zero at the beginning, because the ions are independent of each other then:

$$
C_{ij}(t) = \langle Z_i Z_j \rangle - \langle Z_i \rangle \langle Z_j \rangle
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

IONS, COUPLING = 11, 1.0
EXPONENTS = (0.63, 0.83, 1.00, 1.19)                    # the values of the experiment

qubits = pt.Qubits(IONS)
x, z = qubits.pauli_x, qubits.pauli_z
start = qubits.computational_basis_state([1] * IONS)


def strength(i, j, exponent):
    return COUPLING / abs(i - j) ** exponent if i != j else 0.0


def hamiltonian(exponent):
    return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))


def correlation(i, j, exponent, time):
    evolution = pt.time_evolution(hamiltonian(exponent), time)
    values = [pt.expectation(observable, start, evolution).compute().value
              for observable in (z[i] * z[j], z[i], z[j])]
    return values[0] - values[1] * values[2]


def exact(i, j, exponent, time):
    others = [k for k in range(IONS) if k not in (i, j)]
    first = np.array([strength(i, k, exponent) for k in others])
    second = np.array([strength(j, k, exponent) for k in others])
    together = (np.prod(np.cos(2 * (first + second) * time))
                + np.prod(np.cos(2 * (first - second) * time))) / 2
    alone = np.prod(np.cos(2 * first * time)) * np.prod(np.cos(2 * second * time))
    return together - alone * np.cos(2 * strength(i, j, exponent) * time) ** 2


if __name__ == "__main__":
    print("exponent   ions     J t = 0.1   exact       J t = 0.3   exact")
    for exponent in EXPONENTS:
        for other in (1, 5, 10):
            row = [function(0, other, exponent, time) for time in (0.1, 0.3)
                   for function in (correlation, exact)]
            print(f"{exponent:.2f}       1, {other + 1:<2}"
                  + "".join(f"   {value:+.6f}" for value in row))
```

## Output

Printed by this program in 2 s on a CPU.

```text
exponent   ions     J t = 0.1   exact       J t = 0.3   exact
0.63       1, 2    +0.038518   +0.038518   +0.258411   +0.258411
0.63       1, 6    +0.008022   +0.008022   +0.138764   +0.138764
0.63       1, 11   +0.003562   +0.003562   +0.076342   +0.076342
0.83       1, 2    +0.038241   +0.038241   +0.244204   +0.244204
0.83       1, 6    +0.004077   +0.004077   +0.076419   +0.076419
0.83       1, 11   +0.001343   +0.001343   +0.030523   +0.030523
1.00       1, 2    +0.038254   +0.038254   +0.242623   +0.242623
1.00       1, 6    +0.002308   +0.002308   +0.044985   +0.044985
1.00       1, 11   +0.000588   +0.000588   +0.013453   +0.013453
1.19       1, 2    +0.038330   +0.038330   +0.244926   +0.244926
1.19       1, 6    +0.001230   +0.001230   +0.024599   +0.024599
1.19       1, 11   +0.000234   +0.000234   +0.005272   +0.005272
```

## Why the result is right

The exact column is Eq. (4) of the paper. All terms of the Hamiltonian commute, so that every ion turns by an angle that depends only on the states of the others, and the correlation becomes a product of cosines. PathTube does not use this and follows the state of the 11 ions. The two share only the couplings.

At $Jt = 0.1$ the correlation of the two ends is about 15 times larger for $\alpha = 0.63$ than for $\alpha = 1.19$. The nearest neighbours hardly notice the difference.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### The XY model

The experiment also used couplings in two directions. Their terms do not commute, and the formula does not apply any more.

```diff
-def hamiltonian(exponent):
-    return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))
+def hamiltonian(exponent):
+    return sum(strength(i, j, exponent) * (x[i] * x[j] + z[i] * z[j]) / 2
+               for j in range(IONS) for i in range(j))
```

Output (3 s):

```text
exponent   ions     J t = 0.1   exact       J t = 0.3   exact
0.63       1, 2    +0.009711   +0.038518   +0.071100   +0.258411
0.63       1, 6    +0.001545   +0.008022   +0.029604   +0.138764
0.63       1, 11   +0.000672   +0.003562   +0.015484   +0.076342
0.83       1, 2    +0.009761   +0.038241   +0.073239   +0.244204
0.83       1, 6    +0.000800   +0.004077   +0.014778   +0.076419
0.83       1, 11   +0.000261   +0.001343   +0.005823   +0.030523
1.00       1, 2    +0.009801   +0.038254   +0.075607   +0.242623
1.00       1, 6    +0.000459   +0.002308   +0.008447   +0.044985
1.00       1, 11   +0.000117   +0.000588   +0.002499   +0.013453
1.19       1, 2    +0.009835   +0.038330   +0.077797   +0.244926
1.19       1, 6    +0.000247   +0.001230   +0.004532   +0.024599
1.19       1, 11   +0.000048   +0.000234   +0.000971   +0.005272
```

### A single excited ion

P. Jurcevic et al., Nature 511, 202 (2014), excited one ion in a chain of 15 and followed the excitation. It moves like one particle that can hop between all sites, so the exact value comes from a matrix with 15 rows. The last column is the probability of finding it on the ion itself, its neighbour, or the end of the chain.

```diff
-IONS, COUPLING = 11, 1.0
-EXPONENTS = (0.63, 0.83, 1.00, 1.19)                    # the values of the experiment
+IONS, COUPLING = 15, 1.0
+EXPONENTS = (0.75, 1.07, 1.41)

-x, z = qubits.pauli_x, qubits.pauli_z
-start = qubits.computational_basis_state([1] * IONS)
+x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
+start = qubits.computational_basis_state([int(ion == IONS // 2) for ion in range(IONS)])

-    return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))
+    return sum(strength(i, j, exponent) * (x[i] * x[j] + y[i] * y[j]) / 2
+               for j in range(IONS) for i in range(j))

-    print("exponent   ions     J t = 0.1   exact       J t = 0.3   exact")
+    print("exponent   ion   J t = 1    exact")

-        for other in (1, 5, 10):
-            row = [function(0, other, exponent, time) for time in (0.1, 0.3)
-                   for function in (correlation, exact)]
-            print(f"{exponent:.2f}       1, {other + 1:<2}"
-                  + "".join(f"   {value:+.6f}" for value in row))
+        evolution = pt.time_evolution(hamiltonian(exponent), 1.0)
+        couplings = [[strength(i, j, exponent) for j in range(IONS)] for i in range(IONS)]
+        levels, waves = np.linalg.eigh(couplings)
+        wave = waves @ (np.exp(-1j * levels) * waves[IONS // 2])
+        for ion in (7, 8, 14):
+            result = pt.expectation((1 - z[ion]) / 2, start, evolution).compute()
+            print(f"{exponent:.2f}       {ion + 1:<2}    {result.value:.4f}"
+                  f"     {abs(wave[ion]) ** 2:.4f}")
```

Output (less than 1 s):

```text
exponent   ion   J t = 1    exact
0.75       8     0.5452     0.5457
0.75       9     0.1439     0.1439
0.75       15    0.0121     0.0119
1.07       8     0.3744     0.3737
1.07       9     0.1195     0.1189
1.07       15    0.0121     0.0119
1.41       8     0.2197     0.2188
1.41       9     0.1706     0.1697
1.41       15    0.0045     0.0044
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
