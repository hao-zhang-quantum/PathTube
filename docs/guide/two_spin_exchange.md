# Exchange between two spins

One spin points up and its neighbour points down. The exchange interaction between them swaps the two directions, and swaps them back after twice the time. The frequency is the energy difference between the singlet and the triplet state of the pair.

- System: two spins
- Lattice: none
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 2 spins
- Compared with: exact formula

## Model

Two spins $\mathbf{S}_1$ and $\mathbf{S}_2$ with an exchange interaction $J$ have the Hamiltonian

$$
H = J \, \mathbf{S}_1 \cdot \mathbf{S}_2
$$

The singlet has the energy $-3J/4$ and each of the three triplet states has $J/4$. The state with one spin up and one spin down is the sum of the singlet and one triplet state. Their phases differ by $Jt$ after the time $t$, and at $t = \pi/J$ the sum has turned into the state with both spins reversed.

## Observable

The z components of both spins are measured, and the square of the total spin, which the exchange interaction conserves:

$$
\langle S_1^z \rangle = \frac{\langle Z_1 \rangle}{2}, \qquad \langle S_2^z \rangle = \frac{\langle Z_2 \rangle}{2}, \qquad \langle (\mathbf{S}_1 + \mathbf{S}_2)^2 \rangle = \frac{3}{2} + 2 \, \langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0

qubits = pt.Qubits(2)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
product = (x[0] * x[1] + y[0] * y[1] + z[0] * z[1]) / 4                  # S_1 . S_2
hamiltonian = EXCHANGE * product + FIELD_DIFFERENCE / 4 * (z[0] - z[1])

up_down = qubits.computational_basis_state([0, 1])
observables = [z[0] / 2, z[1] / 2, 3 / 2 + 2 * product]                  # S_1z, S_2z, total spin


def measured(time):
    evolution = pt.time_evolution(hamiltonian, time)
    return [pt.expectation(observable, up_down, evolution).compute(target_error=1e-4).value
            for observable in observables]


def exact(time):
    """The z component of the first spin."""
    frequency = np.hypot(EXCHANGE, FIELD_DIFFERENCE)
    return 0.5 - (EXCHANGE / frequency * np.sin(frequency * time / 2)) ** 2


if __name__ == "__main__":
    print("J t/pi   first spin   exact     second spin   total spin squared")
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0, 2.0):
        time = fraction * np.pi / EXCHANGE
        first, second, squared = np.round(measured(time), 6) + 0.0
        print(f"{fraction:.2f}     {first:7.4f}     {exact(time):7.4f}     {second:7.4f}       {squared:.4f}")
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
J t/pi   first spin   exact     second spin   total spin squared
0.00      0.5000      0.5000     -0.5000       1.0000
0.25      0.3536      0.3536     -0.3536       1.0000
0.50      0.0000      0.0000      0.0000       1.0000
0.75     -0.3536     -0.3536      0.3536       1.0000
1.00     -0.5000     -0.5000      0.5000       1.0000
2.00      0.5000      0.5000     -0.5000       1.0000
```

## Why the result is right

The exact column follows from the two energies, without any calculation on a computer:

$$
\langle S_{1z} \rangle = \frac{1}{2} \cos J t
$$

The sum of the two $z$ components stays 0. The square of the total spin stays 1, half way between the 0 of the singlet and the 2 of the triplet, because the exchange interaction does not change the share of either.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Field difference between the spins

A field difference $b$ between the two spins makes the energies of up-down and down-up different. The oscillation becomes faster and no longer complete.

```diff
-EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0
+EXCHANGE, FIELD_DIFFERENCE = 1.0, 1.0
```

Output (less than 1 s):

```text
J t/pi   first spin   exact     second spin   total spin squared
0.00      0.5000      0.5000     -0.5000       1.0000
0.25      0.3611      0.3610     -0.3611       1.2780
0.50      0.0986      0.0986     -0.0986       1.8028
0.75      0.0046      0.0045     -0.0046       1.9910
1.00      0.1834      0.1834     -0.1834       1.6332
2.00      0.0355      0.0354     -0.0355       1.9291
```

### Singlet at the start

The singlet is not a product state, so three gates prepare it. Without a field difference it would not change at all. With one it turns into a triplet and back. The formula now gives the probability of the singlet, $1/4 - \langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle$.

```diff
-EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0
+EXCHANGE, FIELD_DIFFERENCE = 1.0, 1.0

-observables = [z[0] / 2, z[1] / 2, 3 / 2 + 2 * product]                  # S_1z, S_2z, total spin
+observables = [1 / 4 - product, z[1] / 2, 3 / 2 + 2 * product]           # singlet, S_2z, total spin
+singlet = pt.Circuit([pt.gates.hadamard(0), pt.gates.controlled_not(0, 1), pt.gates.pauli_z(0)])

-    evolution = pt.time_evolution(hamiltonian, time)
+    evolution = singlet.then(pt.time_evolution(hamiltonian, time))

-    """The z component of the first spin."""
+    """The probability of the singlet."""

-    return 0.5 - (EXCHANGE / frequency * np.sin(frequency * time / 2)) ** 2
+    return 1 - (FIELD_DIFFERENCE / frequency * np.sin(frequency * time / 2)) ** 2

-    print("J t/pi   first spin   exact     second spin   total spin squared")
+    print("J t/pi   singlet      exact     second spin   total spin squared")
```

Output (less than 1 s):

```text
J t/pi   singlet      exact     second spin   total spin squared
0.00      1.0000      1.0000      0.0000       0.0000
0.25      0.8610      0.8610      0.1389       0.2781
0.50      0.5986      0.5986      0.4014       0.8029
0.75      0.5045      0.5045      0.4955       0.9910
1.00      0.6834      0.6834      0.3166       0.6331
2.00      0.5354      0.5354      0.4645       0.9291
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
