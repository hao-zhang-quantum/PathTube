# Neutrino oscillations

A muon neutrino leaves an accelerator and arrives as a tau neutrino at a detector several hundred kilometres away. The three flavours are sums of three states with different masses, whose phases grow at different rates. This program computes the probability of every flavour along the way.

- System: one particle on a lattice
- Lattice: all pairs
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 3 flavours
- Compared with: exact formula

## Model

The state with the mass $m_j$ gets the phase $m_j^2 L/2E$ on the distance $L$ at the energy $E$. In the basis of the flavours the Hamiltonian is a complex matrix with the mixing matrix $U$, and $L/E$ takes the place of the time:

$$
H_{\alpha\beta} = \sum_j U_{\alpha j} \frac{m_j^2}{2} U^*_{\beta j}
$$

Each flavour becomes one qubit, $|1\rangle$ if the neutrino has it. The matrix element between two flavours is a hop $(XX + YY)/2$ for its real part and $(YX - XY)/2$ for its imaginary part.

The angles and mass differences in the program are rounded values of the global fit NuFIT 6.0 (arXiv:2410.05380) for the normal order of the masses. With $L$ in kilometres, $E$ in GeV and $m_j$ in electronvolts, the phase is $2.534 \, m_j^2 L/E$.

## Observable

The measured value is the probability of finding the flavour $\beta$ after the distance $L$, if the neutrino started with the flavour $\alpha$:

$$
P_{\alpha \to \beta} = \frac{1 - \langle Z_\beta \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

FLAVOURS = ["electron", "muon", "tau"]
START = 1                                                                # a muon neutrino
ANGLE_12, ANGLE_13, ANGLE_23, CP_PHASE = np.radians([33.7, 8.5, 48.5, 177])
MASSES_SQUARED = np.array([0, 7.49e-5, 2.534e-3])                        # in eV^2, from the lightest


def mixing_matrix():
    turn = lambda angle: (np.cos(angle), np.sin(angle))
    (c12, s12), (c13, s13), (c23, s23) = turn(ANGLE_12), turn(ANGLE_13), turn(ANGLE_23)
    phase = np.exp(1j * CP_PHASE)
    return (np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]])
            @ np.array([[c13, 0, s13 / phase], [0, 1, 0], [-s13 * phase, 0, c13]])
            @ np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]]))


mixing = mixing_matrix()
matrix = 2.534 * mixing @ np.diag(MASSES_SQUARED) @ mixing.conj().T

qubits = pt.Qubits(3)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
has_flavour = [(1 - z[flavour]) / 2 for flavour in range(3)]
hamiltonian = sum(matrix[i, i].real * has_flavour[i] for i in range(3))
for i, j in ((0, 1), (0, 2), (1, 2)):
    hamiltonian += matrix[i, j].real / 2 * (x[i] * x[j] + y[i] * y[j])
    hamiltonian += matrix[i, j].imag / 2 * (y[i] * x[j] - x[i] * y[j])


def probabilities(distance_over_energy):
    """Of the three flavours, at a distance in km divided by the energy in GeV."""
    start = qubits.computational_basis_state([int(flavour == START) for flavour in range(3)])
    evolution = pt.time_evolution(hamiltonian, distance_over_energy)
    return [pt.expectation(has_flavour[flavour], start, evolution).compute(target_error=1e-4).value
            for flavour in range(3)]


def exact(distance_over_energy):
    phases = np.exp(-2.534j * MASSES_SQUARED * distance_over_energy)
    return abs(mixing @ (phases * mixing[START].conj())) ** 2


if __name__ == "__main__":
    print(f"start: {FLAVOURS[START]} neutrino")
    print("L/E (km/GeV)   electron   muon    tau        exact")
    for ratio in (0, 100, 250, 500, 1000, 15000):
        print(f"{ratio:6d}         " + "{:.4f}    {:.4f}  {:.4f}     {:.4f}  {:.4f}  {:.4f}".format(
            *np.abs(probabilities(ratio)), *exact(ratio)))
```

## Output

Printed by this program in 1 s on a CPU.

```text
start: muon neutrino
L/E (km/GeV)   electron   muon    tau        exact
     0         0.0000    1.0000  0.0000     0.0000  1.0000  0.0000
   100         0.0040    0.9060  0.0901     0.0040  0.9060  0.0901
   250         0.0213    0.5072  0.4715     0.0213  0.5071  0.4715
   500         0.0481    0.0096  0.9424     0.0481  0.0096  0.9424
  1000         0.0024    0.9977  0.0000     0.0024  0.9976  0.0000
 15000         0.2507    0.6467  0.1025     0.2507  0.6467  0.1025
```

## Why the result is right

The exact columns are the formula for the oscillation of three flavours:

$$
P_{\alpha \to \beta} = \left| \sum_j U_{\beta j} U^*_{\alpha j} \, e^{-i m_j^2 L / 2E} \right|^2
$$

The formula shares the mixing matrix with the program. It works with the three masses, for which the evolution is a phase, and the program works with the flavours, between which the neutrino hops. The three probabilities add up to 1, because there is always one neutrino.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Electron antineutrinos from a reactor

For antineutrinos the sign of the phase $\delta$ is reversed. Starting from the electron flavour, a detector that is a few kilometres away sees only the small dip from $\theta_{13}$. For a reactor energy of 0.004 GeV, the last line is a distance of 60 km.

```diff
-START = 1                                                                # a muon neutrino
+START = 0                                                                # an electron antineutrino

-    phase = np.exp(1j * CP_PHASE)
+    phase = np.exp(-1j * CP_PHASE)
```

Output (1 s):

```text
start: electron neutrino
L/E (km/GeV)   electron   muon    tau        exact
     0         1.0000    0.0000  0.0000     1.0000  0.0000  0.0000
   100         0.9916    0.0040  0.0045     0.9916  0.0040  0.0045
   250         0.9560    0.0213  0.0227     0.9560  0.0213  0.0227
   500         0.9128    0.0481  0.0392     0.9128  0.0481  0.0392
  1000         0.9924    0.0024  0.0052     0.9924  0.0024  0.0053
 15000         0.1546    0.2507  0.5946     0.1546  0.2507  0.5947
```

### Neutrinos in matter

In the earth the electron neutrino has an additional energy from the electrons around it, which is proportional to their density. The matrix is no longer diagonal for the three masses, so the exact columns now use its eigenvectors. The program is for a beam of 3 GeV in rock.

```diff
-matrix = 2.534 * mixing @ np.diag(MASSES_SQUARED) @ mixing.conj().T
+matrix = 2.534 * mixing @ np.diag(MASSES_SQUARED) @ mixing.conj().T
+matrix[0, 0] += 2.534 * 1.52e-4 * 0.5 * 2.8 * 3                          # electrons, density, energy

-    phases = np.exp(-2.534j * MASSES_SQUARED * distance_over_energy)
-    return abs(mixing @ (phases * mixing[START].conj())) ** 2
+    levels, states = np.linalg.eigh(matrix)
+    phases = np.exp(-1j * levels * distance_over_energy)
+    return abs(states @ (phases * states[START].conj())) ** 2
```

Output (1 s):

```text
start: muon neutrino
L/E (km/GeV)   electron   muon    tau        exact
     0         0.0000    1.0000  0.0000     0.0000  1.0000  0.0000
   100         0.0040    0.9060  0.0900     0.0040  0.9060  0.0900
   250         0.0235    0.5073  0.4692     0.0235  0.5073  0.4692
   500         0.0726    0.0076  0.9199     0.0726  0.0075  0.9199
  1000         0.0585    0.9394  0.0021     0.0585  0.9394  0.0021
 15000         0.1241    0.7077  0.1682     0.1241  0.7077  0.1682
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
