# Coherent and squeezed states

The ground state of a harmonic oscillator is pushed aside and released. It swings back and forth like a classical particle and keeps its shape, which makes it a coherent state. This program follows the average position and the width of the packet.

- System: one particle on a line
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: sum over sites
- Size: 45 grid points
- Compared with: exact formula

## Model

With $\hbar = m = \omega = 1$ the Hamiltonian is

$$
H = \frac{p^2}{2} + \frac{x^2}{2}
$$

The packet starts at rest at the position $x_0$ with the width $\sigma$. The ground state has the width $\sigma = 1/\sqrt{2}$.

Every point of the grid becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without. The kinetic energy becomes hops $(XX + YY)/2$ over up to three points, and the potential multiplies the occupations $(1 - Z)/2$. The gates in `prepare` write the wave function onto the grid.

## Observable

The averages of the position and of its square are sums over the occupations of the grid points $x_i$:

$$
\langle x \rangle = \sum_i x_i \, \langle n_i \rangle, \qquad \langle x^2 \rangle = \sum_i x_i^2 \, \langle n_i \rangle, \qquad n_i = \frac{1 - Z_i}{2}
$$

The width of the packet is $\sqrt{\langle x^2 \rangle - \langle x \rangle^2}$.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, SPACING = 45, 0.25
START, WIDTH = -2.0, np.sqrt(1 / 2)
PERIOD, STEPS = 2 * np.pi, 200

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))
potential = sum(position[i] ** 2 / 2 * occupation[i] for i in range(SITES))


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


packet = prepare(np.exp(-(position - START) ** 2 / (4 * WIDTH ** 2)))


def average(values):
    """The average of a function of the position after every time step."""
    observable = sum(values[site] * occupation[site] for site in range(SITES))
    evolution = packet.then(
        pt.time_evolution(kinetic + potential, PERIOD, time_step=PERIOD / STEPS, order=4))
    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
    return series.values[-STEPS - 1:]                          # without the gates of `prepare`


def center_and_width():
    center = average(position)
    return center, np.sqrt(average(position ** 2) - center ** 2)


def exact(time):
    spreading = np.sin(time) / (2 * WIDTH)
    return START * np.cos(time), np.sqrt((WIDTH * np.cos(time)) ** 2 + spreading ** 2)


if __name__ == "__main__":
    centers, widths = center_and_width()
    print("time     center   exact    width   exact")
    for fraction in (0.0, 0.125, 0.25, 0.5, 1.0):
        step, (center, width) = round(fraction * STEPS), exact(fraction * PERIOD)
        print(f"{fraction:.3f} T  {centers[step]:6.2f}  {center:6.2f}    "
              f"{widths[step]:5.2f}   {width:5.2f}")
```

## Output

Printed by this program in 15 s on a CPU.

```text
time     center   exact    width   exact
0.000 T   -2.00   -2.00     0.71    0.71
0.125 T   -1.41   -1.41     0.71    0.71
0.250 T   -0.00   -0.00     0.71    0.71
0.500 T    2.00    2.00     0.71    0.71
1.000 T   -2.00   -2.00     0.71    0.71
```

## Why the result is right

The exact columns are the textbook result for the continuous oscillator:

$$
\langle x \rangle = x_0 \cos t, \qquad (\Delta x)^2 = \sigma^2 \cos^2 t + \frac{\sin^2 t}{4 \sigma^2}
$$

The first formula is the classical motion and holds for every width. The second one is constant only for $\sigma = 1/\sqrt{2}$. Neither of them contains the grid, and all values agree with them to 0.01.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Squeezed state

A packet that is narrower than the ground state becomes wider after a quarter of a period, and has its first width again after half a period. The center moves as before.

```diff
-START, WIDTH = -2.0, np.sqrt(1 / 2)
+START, WIDTH = -2.0, 0.45
```

Output (15 s):

```text
time     center   exact    width   exact
0.000 T   -2.00   -2.00     0.45    0.45
0.125 T   -1.41   -1.41     0.85    0.85
0.250 T   -0.00   -0.00     1.11    1.11
0.500 T    2.00    2.00     0.45    0.45
1.000 T   -2.00   -2.00     0.45    0.45
```

### Anharmonic potential

With an additional $x^4$ the average position no longer follows the classical path, which is now computed from Newton's equation. The parts of the packet with different energies swing with different periods and lose step.

```diff
-potential = sum(position[i] ** 2 / 2 * occupation[i] for i in range(SITES))
+potential = sum((position[i] ** 2 / 2 + position[i] ** 4 / 20) * occupation[i] for i in range(SITES))

-    spreading = np.sin(time) / (2 * WIDTH)
-    return START * np.cos(time), np.sqrt((WIDTH * np.cos(time)) ** 2 + spreading ** 2)
+    place, velocity, steps = START, 0.0, 2000
+    for _ in range(steps):
+        velocity -= (place + place ** 3 / 5) * time / steps / 2
+        place += velocity * time / steps
+        velocity -= (place + place ** 3 / 5) * time / steps / 2
+    return place, WIDTH

-    print("time     center   exact    width   exact")
+    print("time     center   class.   width   start")
```

Output (15 s):

```text
time     center   class.   width   start
0.000 T   -2.00   -2.00     0.71    0.71
0.125 T   -0.93   -1.05     0.45    0.71
0.250 T    0.97    0.76     0.83    0.71
0.500 T    0.83    1.32     0.72    0.71
1.000 T    0.66    0.13     1.32    0.71
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
