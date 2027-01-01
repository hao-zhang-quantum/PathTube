# Decay and the golden rule

An excited atom is coupled to many modes of the electromagnetic field, and each coupling is weak. Together they make the atom decay, and the probability of finding it excited falls exponentially. Fermi's golden rule gives the rate. This program follows one atom and 61 modes.

- System: one particle on a lattice
- Lattice: star
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 1 level and 61 modes
- Compared with: exact formula

## Model

The level has the energy 0. The modes have the energies $\omega_k$ at equal distances $\delta$, from $-6$ to $6$, and all of them have the same coupling $g$:

$$
H = \sum_k \omega_k \, a^\dagger_k a_k + g \sum_k \left( a^\dagger_k b + b^\dagger a_k \right)
$$

The golden rule needs the density of the modes, which is $1/\delta$, and gives the rate

$$
\Gamma = 2\pi \frac{g^2}{\delta}
$$

The level and each mode become one qubit, $|1\rangle$ if the excitation is there. The coupling is a hop $(XX + YY)/2$ between the level and a mode. There is always one excitation, so PathTube follows 62 configurations and not $2^{62}$.

## Observable

The measured value is the probability that the level is still excited at the time $t$. The golden rule predicts that it decays exponentially:

$$
P(t) = \langle b^\dagger b \rangle = \frac{1 - \langle Z_0 \rangle}{2} \approx e^{-\Gamma t}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

MODES, SPACING, COUPLING = 61, 0.2, 0.1
LEVEL_ENERGY = 0.0
RATE = 2 * np.pi * COUPLING ** 2 / SPACING
energies = SPACING * (np.arange(MODES) - MODES // 2)

qubits = pt.Qubits(MODES + 1)                                            # qubit 0 is the level
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
excited = [(1 - z[site]) / 2 for site in range(MODES + 1)]
start = qubits.computational_basis_state([1] + [0] * MODES)

hamiltonian = (
    LEVEL_ENERGY * excited[0] + sum(energies[k] * excited[k + 1] for k in range(MODES))
    + COUPLING / 2 * sum(x[0] * x[k + 1] + y[0] * y[k + 1] for k in range(MODES)))


def probability(site, time):
    """Of finding the excitation in the level (site 0) or in the mode with the number site - 1."""
    evolution = pt.time_evolution(hamiltonian, time)
    return pt.expectation(excited[site], start, evolution).compute(target_error=1e-3).value


def exact(site, time):
    """From the eigenvectors of the Hamiltonian as a matrix."""
    matrix = np.diag(np.append(LEVEL_ENERGY, energies))
    matrix[0, 1:] = matrix[1:, 0] = COUPLING
    levels, states = np.linalg.eigh(matrix)
    return abs(states[site] @ (np.exp(-1j * levels * time) * states[0])) ** 2


if __name__ == "__main__":
    print(f"rate of the golden rule {RATE:.4f}")
    print("time    PathTube   golden rule   exact")
    for time in (0.0, 1.0, 2.0, 5.0, 10.0, 15.0):
        print(f"{time:4.1f}    {probability(0, time):.4f}     {np.exp(-RATE * time):.4f}        {exact(0, time):.4f}")
```

## Output

Printed by this program in 3 s on a CPU.

```text
rate of the golden rule 0.3142
time    PathTube   golden rule   exact
 0.0    1.0000     1.0000        1.0000
 1.0    0.7492     0.7304        0.7490
 2.0    0.5448     0.5335        0.5447
 5.0    0.2089     0.2079        0.2089
10.0    0.0423     0.0432        0.0422
15.0    0.0086     0.0090        0.0086
```

## Why the result is right

The column of the golden rule is $e^{-\Gamma t}$ and contains no free parameter. It holds for a level in an infinite continuum. The modes of this program end at the energies $\pm 6$, which makes the decay start a little later and explains the differences of up to 0.02 in the table.

The exact column has the same 61 modes. It uses the matrix of the Hamiltonian for one excitation, and shares no qubits and no time steps with the program.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Energies of the emitted light

After the decay the excitation is in the modes near the energy of the level. Their probabilities follow a Lorentzian line of the width $\Gamma$, so a short life means an uncertain energy.

```diff
-if __name__ == "__main__":
+if __name__ == "__main__":
+    print("energy   PathTube   Lorentzian")
+    for site in (31, 32, 33, 35, 41):
+        line = COUPLING ** 2 / (energies[site - 1] ** 2 + RATE ** 2 / 4)
+        print(f"{energies[site - 1]:.1f}      {probability(site, 25.0):.4f}     {line:.4f}")
+    print()
```

Output (14 s):

```text
energy   PathTube   Lorentzian
0.0      0.3905     0.4053
0.2      0.1562     0.1546
0.4      0.0575     0.0541
0.8      0.0153     0.0150
2.0      0.0025     0.0025

rate of the golden rule 0.3142
time    PathTube   golden rule   exact
 0.0    1.0000     1.0000        1.0000
 1.0    0.7492     0.7304        0.7490
 2.0    0.5448     0.5335        0.5447
 5.0    0.2089     0.2079        0.2089
10.0    0.0423     0.0432        0.0422
15.0    0.0086     0.0090        0.0086
```

### Return after a long time

Modes at equal distances are in phase again after the time $2\pi/\delta = 31.4$, and the excitation comes back to the level. In a real continuum this time is infinite.

```diff
-    for time in (0.0, 1.0, 2.0, 5.0, 10.0, 15.0):
+    for time in (20.0, 30.0, 32.0, 34.0, 36.0, 40.0):
```

Output (16 s):

```text
rate of the golden rule 0.3142
time    PathTube   golden rule   exact
20.0    0.0018     0.0019        0.0018
30.0    0.0001     0.0001        0.0001
32.0    0.0279     0.0000        0.0279
34.0    0.3036     0.0000        0.3036
36.0    0.5077     0.0000        0.5076
40.0    0.4981     0.0000        0.4980
```

### Level outside the band

At the energy 7 there are no modes, and the level can no longer give its energy away. The golden rule now has the density 0, so the level stays occupied except for a small oscillation.

```diff
-LEVEL_ENERGY = 0.0
-RATE = 2 * np.pi * COUPLING ** 2 / SPACING
+LEVEL_ENERGY = 7.0
+RATE = 0.0
```

Output (4 s):

```text
rate of the golden rule 0.0000
time    PathTube   golden rule   exact
 0.0    1.0000     1.0000        1.0000
 1.0    0.9054     1.0000        0.9053
 2.0    0.8882     1.0000        0.8881
 5.0    0.9300     1.0000        0.9298
10.0    0.9226     1.0000        0.9224
15.0    0.9151     1.0000        0.9150
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
