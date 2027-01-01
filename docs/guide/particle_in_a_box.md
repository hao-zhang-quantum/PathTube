# Particle in a box

A wave packet at rest in the left part of a box spreads and is reflected by the walls until the density looks irregular. After a time that depends only on the mass and the width of the box it is back in its original form, and after half of that time it is its own mirror image on the right.

- System: one particle on a line
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: sum over sites
- Size: 19 grid points
- Compared with: exact formula

## Model

With $\hbar = m = 1$ and walls at 0 and 1, the stationary states are sine waves with the energies

$$
E_n = \frac{\pi^2 n^2}{2}
$$

All energies are multiples of the first one, so after the time $T = 2\pi/E_1 = 4/\pi$ every phase $E_n T$ is a multiple of $2\pi$.

Every point of the grid becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without, and $p^2/2$ becomes hops $(XX + YY)/2$ over up to three points. The wave function vanishes at a wall and continues behind it with the opposite sign. So a hop that would end behind a wall ends at the mirror image of that point, with a minus sign. The gates in `prepare` write the wave function onto the grid.

## Observable

The average position is a sum over the occupations of the grid points $x_i$:

$$
\langle x \rangle = \sum_i x_i \, \langle n_i \rangle, \qquad n_i = \frac{1 - Z_i}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, STEPS = 19, 800
SPACING = 1 / (SITES + 1)
REVIVAL = 4 / np.pi

position = SPACING * np.arange(1, SITES + 1)
wave = np.exp(-(position - 0.3) ** 2 / (4 * 0.1 ** 2))

qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))


def kinetic(i, j):
    """The element of p^2/2 between two points, with the mirror images behind both walls."""
    weights = {0: 49 / 18, 1: -3 / 2, 2: 3 / 20, 3: -1 / 90}
    direct, left, right = abs(i - j), i + j + 2, 2 * SITES - i - j
    return (weights.get(direct, 0) - weights.get(left, 0) - weights.get(right, 0)) / (2 * SPACING ** 2)


hamiltonian = sum(kinetic(i, i) * occupation[i] for i in range(SITES)) + sum(
    kinetic(i, j) / 2 * (x[i] * x[j] + y[i] * y[j])
    for i in range(SITES) for j in range(i + 1, min(i + 4, SITES)))


def prepare(wave):
    """The circuit that turns a particle on the first site into this wave function."""
    rest = np.sqrt(np.cumsum(abs(wave[::-1]) ** 2)[::-1])              # from a site to the end
    gates = []
    for site in range(SITES - 1):
        stay, move = wave[site] / rest[site], rest[site + 1] / rest[site]
        gates.append(pt.gates.unitary([[1, 0, 0, 0], [0, np.conj(stay), move, 0],
                                       [0, -move, stay, 0], [0, 0, 0, 1]], site, site + 1))
    last_phase = np.diag([1, wave[-1] / rest[-1]])
    return pt.Circuit(gates + [pt.gates.unitary(last_phase, SITES - 1)])


def average_position():
    """After every time step, from a single calculation."""
    evolution = prepare(wave).then(
        pt.time_evolution(hamiltonian, REVIVAL, time_step=REVIVAL / STEPS, order=4))
    observable = sum(position[site] * occupation[site] for site in range(SITES))
    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
    return series.values[-STEPS - 1:]                          # without the gates of `prepare`


def exact(time):
    """From the sine waves and their energies."""
    number = np.arange(1, SITES + 1)
    sines = np.sin(np.pi * np.outer(position, number))
    phases = np.exp(-1j * np.pi ** 2 * number ** 2 / 2 * time)
    density = abs(sines @ (phases * (sines.T @ wave))) ** 2
    return position @ density / density.sum()


if __name__ == "__main__":
    values = average_position()
    print("time     average position   exact")
    for fraction in (0.0, 0.1, 0.25, 0.5, 1.0):
        value = values[round(fraction * STEPS)]
        print(f"{fraction:.2f} T   {value:.3f}              {exact(fraction * REVIVAL):.3f}")
```

## Output

Printed by this program in 12 s on a CPU.

```text
time     average position   exact
0.00 T   0.301              0.301
0.10 T   0.581              0.581
0.25 T   0.501              0.500
0.50 T   0.699              0.699
1.00 T   0.301              0.301
```

## Why the result is right

The exact column expands the packet in the sine waves and gives each of them the phase of its energy $E_n$ in the continuum. It shares the starting wave function on the grid with the program, but not the kinetic energy on the grid and not the evolution.

The revival is a sensitive test, because the phases $E_n T$ are large. They come out right only if the grid reproduces all energies that matter, and for the packet in this program these are the lowest five.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Two lowest states

The sum of the two lowest states moves back and forth with the period $2\pi/(E_2 - E_1)$. Its average position is $1/2 - (16/9\pi^2) \cos\left((E_2 - E_1) t\right)$.

```diff
-REVIVAL = 4 / np.pi
+REVIVAL = 4 / (3 * np.pi)                             # now the period of the two states

-wave = np.exp(-(position - 0.3) ** 2 / (4 * 0.1 ** 2))
+wave = np.sin(np.pi * position) + np.sin(2 * np.pi * position)
```

Output (12 s):

```text
time     average position   exact
0.00 T   0.320              0.320
0.10 T   0.354              0.354
0.25 T   0.500              0.500
0.50 T   0.680              0.680
1.00 T   0.320              0.320
```

### Sudden expansion of the box

A particle is in the ground state of a box of width 1/2 when the right wall jumps from 1/2 to 1. Its wave function is then no longer a stationary state.

```diff
-wave = np.exp(-(position - 0.3) ** 2 / (4 * 0.1 ** 2))
+wave = np.where(position < 0.5, np.sin(2 * np.pi * position), 0) + 1e-9
```

Output (11 s):

```text
time     average position   exact
0.00 T   0.250              0.250
0.10 T   0.649              0.649
0.25 T   0.500              0.500
0.50 T   0.750              0.750
1.00 T   0.250              0.250
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
