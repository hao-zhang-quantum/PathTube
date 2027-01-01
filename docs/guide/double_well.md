# Double well

In the ammonia molecule the nitrogen atom can be on either side of the plane of the three hydrogen atoms, and it moves from one side to the other through a barrier. A particle in a double well shows the same motion. This program starts it on the left and computes when it is on the right.

- System: one particle on a line
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: sum over sites
- Size: 33 grid points
- Compared with: matrix diagonalization

## Model

With $\hbar = m = 1$ the wells are at $x = \pm b$, and the barrier between them has the height $V$:

$$
H = \frac{p^2}{2} + V \left( \frac{x^2}{b^2} - 1 \right)^2
$$

The two lowest states are spread over both wells, one symmetric and one antisymmetric. A particle on the left is the sum of both. Their energies differ by a small splitting $\Delta$, and after the time $\pi/\Delta$ the sum has become the difference, which is a particle on the right:

$$
P_{\mathrm{left}}(t) \approx \cos^2 \frac{\Delta t}{2}
$$

Every point of the grid becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without. The kinetic energy becomes hops $(XX + YY)/2$ over up to three points, and the gates in `prepare` write the wave function onto the grid.

## Observable

The probability of finding the particle in the left well is a sum over the occupations of the grid points $x_i$ on the left. The point in the middle counts half:

$$
P_{\mathrm{left}} = \sum_{x_i < 0} \langle n_i \rangle + \frac{1}{2} \langle n_{\mathrm{middle}} \rangle, \qquad n_i = \frac{1 - Z_i}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, SPACING, STEPS = 33, 0.3, 1000
BARRIER, DISTANCE = 2.0, 1.5

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))
energies = BARRIER * (position ** 2 / DISTANCE ** 2 - 1) ** 2
potential = sum(energies[i] * occupation[i] for i in range(SITES))
wave = np.exp(-(position + DISTANCE) ** 2 / (4 * 0.5 ** 2))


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


def left(duration):
    """The probability of finding the particle in the left well, after every time step."""
    half = [0.5 if site == SITES // 2 else float(site < SITES // 2) for site in range(SITES)]
    observable = sum(half[site] * occupation[site] for site in range(SITES))
    evolution = prepare(wave).then(
        pt.time_evolution(kinetic + potential, duration, time_step=duration / STEPS, order=4))
    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
    return series.values[-STEPS - 1:]                          # without the gates of `prepare`


hops = {1: -3 / 4, 2: 3 / 40, 3: -1 / 180}                # the same Hamiltonian as a matrix
matrix = np.diag(energies + 49 / 36 / SPACING ** 2) + sum(
    hop / SPACING ** 2 * (np.eye(SITES, k=distance) + np.eye(SITES, k=-distance))
    for distance, hop in hops.items())
levels, waves = np.linalg.eigh(matrix)
splitting = levels[1] - levels[0]


def exact(time):
    """From all eigenvectors of the matrix."""
    final = waves @ (np.exp(-1j * levels * time) * (waves.T @ wave))
    density = abs(final) ** 2 / np.sum(wave ** 2)
    return density[:SITES // 2].sum() + density[SITES // 2] / 2


if __name__ == "__main__":
    period = 2 * np.pi / splitting
    values = left(period)
    print(f"splitting {splitting:.3f}, period T = {period:.1f}")
    print("time     left     exact    two states")
    for fraction in (0.0, 0.125, 0.25, 0.5, 1.0):
        time, value = fraction * period, values[round(fraction * STEPS)]
        print(f"{fraction:.3f} T  {value:.3f}    {exact(time):.3f}    "
              f"{np.cos(splitting * time / 2) ** 2:.3f}")
```

## Output

Printed by this program in 28 s on a CPU.

```text
splitting 0.184, period T = 34.1
time     left     exact    two states
0.000 T  0.998    0.998    1.000
0.125 T  0.836    0.836    0.854
0.250 T  0.506    0.506    0.500
0.500 T  0.093    0.093    0.000
1.000 T  0.942    0.942    1.000
```

## Why the result is right

The column "exact" comes from the eigenvectors of the Hamiltonian as a matrix of 33 by 33 numbers. It shares the grid with the program, but no qubits and no time steps. The levels of the grid are those of the continuum to three digits: a grid with half the spacing gives the same splitting.

The last column is the formula with the two lowest states. It is not exact, because the packet at the start also contains small parts of the higher states, which add a fast ripple to the slow oscillation.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Higher barrier

The barrier is higher by a quarter, the splitting is smaller, and the particle needs more time.

```diff
-BARRIER, DISTANCE = 2.0, 1.5
+BARRIER, DISTANCE = 2.5, 1.5
```

Output (25 s):

```text
splitting 0.143, period T = 43.8
time     left     exact    two states
0.000 T  0.998    0.998    1.000
0.125 T  0.808    0.808    0.854
0.250 T  0.535    0.534    0.500
0.500 T  0.092    0.092    0.000
1.000 T  0.980    0.981    1.000
```

### Wells of different depth

A weak field lowers the right well by an energy of the size of the splitting. Now the particle never gets to the right side completely. In the formula the amplitude of the motion becomes smaller. The number 0.184 in it is the splitting without the field.

```diff
-energies = BARRIER * (position ** 2 / DISTANCE ** 2 - 1) ** 2
+energies = BARRIER * (position ** 2 / DISTANCE ** 2 - 1) ** 2 - 0.1 * position

-              f"{np.cos(splitting * time / 2) ** 2:.3f}")
+              f"{1 - (0.184 / splitting * np.sin(splitting * time / 2)) ** 2:.3f}")
```

Output (26 s):

```text
splitting 0.306, period T = 20.5
time     left     exact    two states
0.000 T  0.998    0.998    1.000
0.125 T  0.803    0.803    0.947
0.250 T  0.828    0.828    0.820
0.500 T  0.612    0.612    0.639
1.000 T  0.942    0.942    1.000
```

### Two states only

The slow motion needs only one spin, with $|0\rangle$ for a particle on the left and $|1\rangle$ for one on the right. The field $\Delta/2$ along $X$ moves it between them.

```diff
-    half = [0.5 if site == SITES // 2 else float(site < SITES // 2) for site in range(SITES)]
-    observable = sum(half[site] * occupation[site] for site in range(SITES))
-    evolution = prepare(wave).then(
-        pt.time_evolution(kinetic + potential, duration, time_step=duration / STEPS, order=4))
-    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
-    return series.values[-STEPS - 1:]                          # without the gates of `prepare`
+    molecule = pt.Qubits(1)
+    hamiltonian = -splitting / 2 * molecule.pauli_x[0]
+    evolution = pt.time_evolution(hamiltonian, duration, time_step=duration / STEPS)
+    on_the_left = (1 + molecule.pauli_z[0]) / 2
+    return pt.expectation(on_the_left, molecule.all_zeros(), evolution).time_series().values
```

Output (less than 1 s):

```text
splitting 0.184, period T = 34.1
time     left     exact    two states
0.000 T  1.000    0.998    1.000
0.125 T  0.854    0.836    0.854
0.250 T  0.500    0.506    0.500
0.500 T  0.000    0.093    0.000
1.000 T  1.000    0.942    1.000
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
