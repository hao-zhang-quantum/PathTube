# Tunnelling through a barrier

A particle runs against a barrier that is higher than its energy. In classical mechanics it always turns back. In quantum mechanics a part of the wave function reaches the other side, and this program computes how large that part is.

- System: one particle on a line
- Lattice: chain
- Evolution: constant Hamiltonian
- Observable: sum over sites
- Size: 61 grid points
- Compared with: exact formula

## Model

With $\hbar = m = 1$ the particle with the average momentum $k$ has the energy $E = k^2/2$ and meets a barrier of height $V$ and width $w$:

$$
H = \frac{p^2}{2} + V \, \theta\left( \frac{w}{2} - |x| \right)
$$

Every point of the grid becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without. The kinetic energy becomes hops $(XX + YY)/2$ over up to three points, and the barrier is an energy on the three points inside it. The gates in `prepare` write a Gaussian packet onto the grid, far to the left of the barrier.

## Observable

The probability of finding the particle behind the barrier is a sum over the occupations of the grid points $x_i$ there:

$$
P = \sum_{x_i > w/2} \langle n_i \rangle, \qquad n_i = \frac{1 - Z_i}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SITES, SPACING = 61, 0.4
START, MOMENTUM, WIDTH = -6.4, 1.5, 2.0
BARRIER_WIDTH, DURATION = 3 * SPACING, 10.0
ENERGY = MOMENTUM ** 2 / 2

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))
in_barrier = sum(occupation[i] for i in range(SITES) if abs(position[i]) < BARRIER_WIDTH / 2)
behind = sum(occupation[i] for i in range(SITES) if position[i] > BARRIER_WIDTH / 2)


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


packet = prepare(np.exp(-(position - START) ** 2 / (4 * WIDTH ** 2) + 1j * MOMENTUM * position))


def transmitted(height):
    """The probability of finding the particle behind the barrier at the end."""
    evolution = packet.then(pt.time_evolution(kinetic + height * in_barrier, DURATION))
    return pt.expectation(behind, first_site, evolution).compute(target_error=0.002).value


def exact(height):
    """The transmission through a rectangular barrier, averaged over the momenta of the packet."""
    momentum = np.linspace(MOMENTUM - 1.4, MOMENTUM + 1.4, 2001)
    share = np.exp(-2 * WIDTH ** 2 * (momentum - MOMENTUM) ** 2)
    inside = np.sqrt(momentum ** 2 - 2 * height + 1e-9j)
    reflection = (height * np.sin(inside * BARRIER_WIDTH) / (momentum * inside)) ** 2
    return np.sum(share / (1 + reflection.real)) / np.sum(share)


if __name__ == "__main__":
    print("V/E    passes    exact")
    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0):
        print(f"{ratio:4.1f}   {transmitted(ratio * ENERGY):.3f}     {exact(ratio * ENERGY):.3f}")
```

## Output

Printed by this program in 25 s on a CPU.

```text
V/E    passes    exact
 0.5   0.864     0.880
 1.0   0.536     0.550
 1.5   0.261     0.267
 2.0   0.118     0.119
 3.0   0.028     0.026
```

## Why the result is right

The last column is the textbook formula for a plane wave with the momentum $p$, which has the momentum $q = \sqrt{p^2 - 2V}$ inside the barrier:

$$
T(p) = \left[ 1 + \frac{V^2 \sin^2 (q w)}{p^2 q^2} \right]^{-1}
$$

For $V > E$ the momentum $q$ is imaginary, and the sine becomes an exponential. The program averages $T(p)$ over the momenta of the packet. The formula shares the shape of the packet with the program, but neither the grid nor the evolution.

The differences of up to 0.02 come from the grid, on which the barrier is only three points wide, and from the slowest parts of the packet, which have not reached the barrier at the end.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Wider barrier

A barrier of five points instead of three lets much less through, and the difference grows with its height.

```diff
-BARRIER_WIDTH, DURATION = 3 * SPACING, 10.0
+BARRIER_WIDTH, DURATION = 5 * SPACING, 10.0
```

Output (20 s):

```text
V/E    passes    exact
 0.5   0.839     0.856
 1.0   0.370     0.373
 1.5   0.089     0.091
 2.0   0.019     0.019
 3.0   0.002     0.001
```

### Well in place of the barrier

A negative height makes a well. The particle is then reflected although nothing stands in its way, except near the depth where half a wavelength fits into the well, here close to $V = -2E$. In a deep well the wavelength is only a few points of the grid, and the difference from the formula grows.

```diff
-    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0):
+    for ratio in (-0.5, -1.0, -1.5, -2.0, -3.0):
```

Output (26 s):

```text
V/E    passes    exact
-0.5   0.955     0.964
-1.0   0.932     0.945
-1.5   0.950     0.963
-2.0   0.978     0.987
-3.0   0.860     0.904
```

### Potential step

At a step the potential stays at $V$ on the whole right side. The formula is now $T = 4 p q / (p + q)^2$ for $p^2 > 2V$, and 0 otherwise. Near $V = E$ the particle is slow behind the step. A part of the packet is then still at the step when the calculation ends, which explains the differences of up to 0.03.

```diff
-in_barrier = sum(occupation[i] for i in range(SITES) if abs(position[i]) < BARRIER_WIDTH / 2)
+in_barrier = sum(occupation[i] for i in range(SITES) if position[i] > -BARRIER_WIDTH / 2)

-    inside = np.sqrt(momentum ** 2 - 2 * height + 1e-9j)
-    reflection = (height * np.sin(inside * BARRIER_WIDTH) / (momentum * inside)) ** 2
-    return np.sum(share / (1 + reflection.real)) / np.sum(share)
+    inside = np.sqrt(np.maximum(momentum ** 2 - 2 * height, 0))
+    return np.sum(share * 4 * momentum * inside / (momentum + inside) ** 2) / np.sum(share)

-    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0):
+    for ratio in (0.2, 0.5, 0.8, 1.0, 1.5):
```

Output (28 s):

```text
V/E    passes    exact
 0.2   0.985     0.994
 0.5   0.904     0.910
 0.8   0.651     0.631
 1.0   0.423     0.397
 1.5   0.064     0.059
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
