# String breaking

Quarks cannot be separated: the energy of the string between them grows with the distance, until it breaks and new quarks appear at the ends. A chain of trapped ions showed this process in real time for a much simpler theory with one dimension of space. This program follows the charges along the string for the couplings of the experiment.

- System: trapped ions
- Lattice: all pairs
- Evolution: constant Hamiltonian
- Observable: correlation
- Size: 13 ions
- Compared with: separate NumPy program
- Paper: [A. De et al., String-breaking dynamics in a quantum simulator, Nature Physics 22, 1823 (2026)](https://doi.org/10.1038/s41567-026-03422-0)

## Model

Charges sit between the ions. There is one wherever two neighbouring spins are opposite, and a region of spins that point down is a string of the electric field:

$$
H = -\sum_{i<j} J_{ij} Z_i Z_j - \sum_i (h + \Delta h_i) Z_i - g \sum_i X_i, \qquad J_{ij} = J \, e^{-0.78 (|i-j|-1)}
$$

The field $h$ gives the string its tension, and $g$ lets charges move and appear in pairs. All 13 spins start down. The additional fields $\Delta h_i$ stand for an infinite chain on both sides that does not move, with one spin down next to each end and all others up, so that two charges are held at the ends of the string.

## Observable

The measured value is the density of charges between the spins $i-1$ and $i$:

$$
q_i = \frac{1 - \langle Z_{i-1} Z_i \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
TIMES = (0.5, 1.0, 2.0, 4.0)

strength = np.exp(-0.78 * (np.arange(200) - 1))         # J_r for the distance r, up to very far ions
strength[0] = 0


def field_of_one_side(distance):
    """From the ions that do not move: the nearest one is down, all others are up."""
    return strength[distance + 1:].sum() - strength[distance]


fields = np.array([TENSION + field_of_one_side(ion + 1) + field_of_one_side(IONS - ion)
                   for ion in range(IONS)])
first_state = [1] * IONS

qubits = pt.Qubits(IONS)
x, z = qubits.pauli_x, qubits.pauli_z
hamiltonian = (-sum(strength[j - i] * z[i] * z[j] for j in range(IONS) for i in range(j))
               - sum(field * spin for field, spin in zip(fields, z)) - MOTION * sum(x))


def charge(bond, time):
    """The density between the ions `bond - 1` and `bond`."""
    evolution = pt.time_evolution(hamiltonian, time)
    start = qubits.computational_basis_state(first_state)
    charge = (1 - z[bond - 1] * z[bond]) / 2
    return pt.expectation(charge, start, evolution).compute(target_error=0.002)


def exact(bonds, time, steps_per_time=10):
    """The same from the power series of the evolution, for all 8192 states."""
    states = np.arange(2 ** IONS)
    spins = np.array([1 - 2 * (states >> ion & 1) for ion in range(IONS)])
    energy = -fields @ spins
    for i in range(IONS):
        for j in range(i):
            energy = energy - strength[i - j] * spins[i] * spins[j]
    state = np.zeros(len(states), complex)
    state[sum(value << ion for ion, value in enumerate(first_state))] = 1
    steps = round(steps_per_time * time)
    for _ in range(steps):
        term = state
        for order in range(1, 40):
            flipped = sum(term[states ^ (1 << ion)] for ion in range(IONS))
            term = -1j * time / steps / order * (energy * term - MOTION * flipped)
            state = state + term
    weights = np.abs(state) ** 2
    return [weights @ (1 - spins[bond - 1] * spins[bond]) / 2 for bond in bonds]


if __name__ == "__main__":
    print("time    bond 1    exact     bond 3    exact     bond 6    exact")
    for time in TIMES:
        row = [value for bond, reference in zip((1, 3, 6), exact((1, 3, 6), time))
               for value in (charge(bond, time).value, reference)]
        print(f"{time:.1f}/J   " + "    ".join(f"{value:.4f}" for value in row))
```

## Output

Printed by this program in 2 s on a CPU.

```text
time    bond 1    exact     bond 3    exact     bond 6    exact
0.5/J   0.2705    0.2716    0.2015    0.2019    0.1835    0.1840
1.0/J   0.2594    0.2601    0.1507    0.1516    0.1058    0.1061
2.0/J   0.2076    0.2078    0.2018    0.2022    0.1690    0.1693
4.0/J   0.1748    0.1750    0.1511    0.1515    0.2901    0.2904
```

## Why the result is right

The exact column adds up the power series of $e^{-iHt}$ for the 8192 states of the chain in ten pieces per unit of time. It has no time step in the sense of PathTube, which divides the Hamiltonian into gates, and shares the couplings and fields with it.

Among the three bonds of the table, the density is highest close to the end of the string (bond 1) up to $Jt = 1$, and in its middle (bond 6) at $Jt = 4$. This is the mechanism that the paper reports: pairs of charges appear at the ends and spread from there.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### A single charge

In the first part of the experiment the left half of the chain points up and the right half down, and the ions outside continue this. One charge sits in the middle. The tension holds it back, and it swings with the period $\pi/h$, which is 7.85 here. The program prints the density at the first position, which is large again after one period.

```diff
-IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
-TIMES = (0.5, 1.0, 2.0, 4.0)
+IONS, MOTION, TENSION = 13, 0.3, 0.4
+TIMES = (2.0, 3.93, 6.0, 7.85)

-fields = np.array([TENSION + field_of_one_side(ion + 1) + field_of_one_side(IONS - ion)
-                   for ion in range(IONS)])
-first_state = [1] * IONS
+fields = np.array([TENSION + strength[ion + 1:].sum() - strength[IONS - ion:].sum()
+                   for ion in range(IONS)])
+first_state = [0] * 6 + [1] * 7

-    print("time    bond 1    exact     bond 3    exact     bond 6    exact")
+    print("time     bond 6    exact     bond 7    exact")

-        row = [value for bond, reference in zip((1, 3, 6), exact((1, 3, 6), time))
+        row = [value for bond, reference in zip((6, 7), exact((6, 7), time))

-        print(f"{time:.1f}/J   " + "    ".join(f"{value:.4f}" for value in row))
+        print(f"{time:.2f}/J   " + "    ".join(f"{value:.4f}" for value in row))
```

Output (3 s):

```text
time     bond 6    exact     bond 7    exact
2.00/J   0.5503    0.5504    0.2133    0.2133
3.93/J   0.2795    0.2795    0.3095    0.3095
6.00/J   0.5842    0.5842    0.1975    0.1975
7.85/J   0.9926    0.9925    0.0057    0.0057
```

### No tension

Without the field $h$ the string costs nothing, and the new charges stay at its ends.

```diff
-IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
+IONS, MOTION, TENSION = 13, 1.0, 0.0
```

Output (2 s):

```text
time    bond 1    exact     bond 3    exact     bond 6    exact
0.5/J   0.2220    0.2231    0.1485    0.1488    0.1303    0.1307
1.0/J   0.1481    0.1486    0.0527    0.0534    0.0317    0.0325
2.0/J   0.1246    0.1250    0.0338    0.0339    0.0374    0.0376
4.0/J   0.2098    0.2102    0.0655    0.0659    0.0466    0.0469
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
