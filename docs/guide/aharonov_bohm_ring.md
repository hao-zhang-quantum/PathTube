# Aharonov-Bohm ring

An electron starts on one side of a ring and reaches the other side along two paths at once. A magnetic field passes through the hole of the ring, where the electron never is. The flux of this field still changes the phase between the two paths, and with it the probability of arriving.

- System: one particle on a lattice
- Lattice: ring
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 40 sites
- Compared with: exact formula

## Model

The electron hops between neighbouring sites of a ring. A flux $\Phi$ through the ring gives a hop around the ring the phase $\varphi = 2\pi \Phi/\Phi_0$, with the flux quantum $\Phi_0 = h/e$. It does not matter how the phase is distributed, and here it sits on a single bond, from the last site to the first:

$$
H = -J \sum_n \left( e^{i \varphi_n} c^\dagger_{n+1} c_n + \mathrm{h.c.} \right), \qquad \sum_n \varphi_n = \varphi
$$

Every site becomes one qubit, $|1\rangle$ with the electron and $|0\rangle$ without. A hop with the phase $\varphi_n$ is $(XX + YY)/2$ times $\cos \varphi_n$ plus $(XY - YX)/2$ times $\sin \varphi_n$.

## Observable

The electron starts on one side of the ring. The measured value is the probability of finding it on the opposite site $s$ at the time $t$:

$$
P_s(t) = \langle c^\dagger_s c_s \rangle = \frac{1 - \langle Z_s \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, TIME = 40, 11.0
OPPOSITE = SITES // 2

bonds = [(site, (site + 1) % SITES) for site in range(SITES)]
qubits = pt.Qubits(pt.Lattice(bonds))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
one_electron = qubits.computational_basis_state([1] + [0] * (SITES - 1))


def hamiltonian(flux):
    """With hopping 1, and with the flux in units of the flux quantum."""
    phases = np.zeros(SITES)
    phases[-1] = 2 * np.pi * flux
    return -sum(np.cos(phase) / 2 * (x[i] * x[j] + y[i] * y[j])
                + np.sin(phase) / 2 * (x[i] * y[j] - y[i] * x[j])
                for phase, (i, j) in zip(phases, bonds))


def probability(flux, site=OPPOSITE, time=TIME):
    evolution = pt.time_evolution(hamiltonian(flux), time)
    occupation = (1 - z[site]) / 2
    return pt.expectation(occupation, one_electron, evolution).compute(target_error=1e-4)


def exact(flux, site=OPPOSITE, time=TIME):
    """The sum over all numbers of turns around the ring, each with its Bessel function."""
    angles = 2 * np.pi * np.arange(400) / 400
    amplitude = 0
    for turns in (-2, -1, 0, 1):
        hops = site + turns * SITES
        bessel = np.mean(np.cos(hops * angles - 2 * time * np.sin(angles)))
        amplitude += 1j ** hops * bessel * np.exp(2j * np.pi * flux * turns)
    return abs(amplitude) ** 2


if __name__ == "__main__":
    print("flux    PathTube   estimated error   exact")
    for flux in (0.0, 0.25, 0.5, 0.75, 1.0):
        result = probability(flux)
        print(f"{flux:.2f}    {result.value:.5f}    {result.estimated_error:.0e}             {exact(flux):.5f}")
```

## Output

Printed by this program in 3 s on a CPU.

```text
flux    PathTube   estimated error   exact
0.00    0.23469    4e-05             0.23469
0.25    0.11736    7e-05             0.11734
0.50    0.00000    5e-15             0.00000
0.75    0.11736    7e-05             0.11734
1.00    0.23469    4e-05             0.23469
```

## Why the result is right

The formula adds the amplitudes of all paths from the start to the site. A path that ends $m$ hops further in one direction has the amplitude $i^m J_m(2Jt)$ with the Bessel function $J_m$, and every full turn around the ring adds the phase $\varphi$. At time 11 only the two direct paths matter, and their sum is

$$
P = 4 J_{20}^2(2Jt) \cos^2 \frac{\varphi}{2}
$$

The probability vanishes at half a flux quantum and returns at a full one. The formula shares the Hamiltonian with the program, but no qubits and no time steps.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Phase spread over all bonds

A vector potential that is the same everywhere on the ring describes the same flux. The Hamiltonian is different, and all probabilities are the same.

```diff
-    phases = np.zeros(SITES)
-    phases[-1] = 2 * np.pi * flux
+    phases = np.full(SITES, 2 * np.pi * flux / SITES)
```

Output (3 s):

```text
flux    PathTube   estimated error   exact
0.00    0.23469    4e-05             0.23469
0.25    0.11736    7e-05             0.11734
0.50    0.00000    8e-15             0.00000
0.75    0.11736    7e-05             0.11734
1.00    0.23469    4e-05             0.23469
```

### One path blocked

When one bond of the left half is cut, the electron arrives along a single path. There is nothing to interfere with, and the flux has no effect.

```diff
-    phases = np.zeros(SITES)
+    phases, intact = np.zeros(SITES), np.arange(SITES) != 30

-    return -sum(np.cos(phase) / 2 * (x[i] * x[j] + y[i] * y[j])
-                + np.sin(phase) / 2 * (x[i] * y[j] - y[i] * x[j])
-                for phase, (i, j) in zip(phases, bonds))
+    return -sum(np.cos(phase) / 2 * (x[i] * x[j] + y[i] * y[j])
+                + np.sin(phase) / 2 * (x[i] * y[j] - y[i] * x[j])
+                for phase, (i, j), whole in zip(phases, bonds, intact) if whole)

-    for turns in (-2, -1, 0, 1):
+    for turns in (0,):
```

Output (2 s):

```text
flux    PathTube   estimated error   exact
0.00    0.05868    4e-05             0.05867
0.25    0.05868    4e-05             0.05867
0.50    0.05868    4e-05             0.05867
0.75    0.05868    4e-05             0.05867
1.00    0.05868    4e-05             0.05867
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
