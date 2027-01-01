# Landau-Zener transition

Two energy levels approach each other, avoid a crossing by a gap, and separate again. Whether a system follows the lower level or jumps to the upper one depends on how fast it is driven through. The same competition decides about chemical reactions, molecules made from cold atoms, and quantum annealers. This program sweeps a two-level system through the crossing and computes the probability that it ends up in the excited state.

- System: a single spin
- Lattice: none
- Evolution: time-dependent Hamiltonian
- Observable: single site
- Size: 1 qubit
- Compared with: exact formula

## Model

The energy difference of the two states changes with the constant speed $v$ from large negative to large positive values, and a coupling $\Delta$ opens a gap at the crossing:

$$
H(t) = \frac{v t}{2} Z + \frac{\Delta}{2} X, \qquad -T \le t \le T
$$

At every moment the energies are $\pm \frac{1}{2} \sqrt{(vt)^2 + \Delta^2}$. The system starts in the ground state of $H(-T)$.

## Observable

The probability of ending in the excited state of $H(T)$ is the expectation value of the projector on this state:

$$
P = \frac{1 + \cos\alpha \, \langle Z \rangle + \sin\alpha \, \langle X \rangle}{2}, \qquad \tan\alpha = \frac{\Delta}{vT}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

GAP, HALF_TIME = 1.0, 20.0

qubits = pt.Qubits(1)
x, z = qubits.pauli_x[0], qubits.pauli_z[0]


def excited(speed):
    """The probability of the excited state at the end of the sweep."""
    def hamiltonian(t):                                   # t runs from 0 to 2T
        return speed * (t - HALF_TIME) / 2 * z + GAP / 2 * x

    start, end = np.arctan2(GAP, -speed * HALF_TIME), np.arctan2(GAP, speed * HALF_TIME)
    ground_state = qubits.product_state([[-np.sin(start / 2), np.cos(start / 2)]])
    projector = (1 + np.cos(end) * z + np.sin(end) * x) / 2
    sweep = pt.time_evolution(hamiltonian, 2 * HALF_TIME, time_step=0.01)
    return pt.expectation(projector, ground_state, sweep).compute(target_error=1e-3)


def exact(speed):
    """The Landau-Zener formula, for a sweep that takes forever."""
    return np.exp(-np.pi * GAP ** 2 / (2 * speed))


if __name__ == "__main__":
    print("speed    PathTube   exact")
    for speed in (0.5, 1.0, 2.0, 5.0):
        print(f"{speed:.1f} Δ²   {excited(speed).value:.5f}    {exact(speed):.5f}")
```

## Output

Printed by this program in 12 s on a CPU.

```text
speed    PathTube   exact
0.5 Δ²   0.04322    0.04321
1.0 Δ²   0.20798    0.20788
2.0 Δ²   0.45593    0.45594
5.0 Δ²   0.73041    0.73040
```

## Why the result is right

The last column is the formula of Landau, Zener, Stückelberg and Majorana from 1932. It follows from the exact solution of the Schrödinger equation with parabolic cylinder functions, for a sweep from $-\infty$ to $\infty$:

$$
P = \exp\left( -\frac{\pi \Delta^2}{2 v} \right)
$$

It shares only the Hamiltonian with the program. The agreement is limited by the finite duration of the sweep. The differences of up to 0.0001 become smaller if `HALF_TIME` grows.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### States that do not follow the field

If the sweep starts in $|0\rangle$ and the measurement at the end asks for $|0\rangle$, and not for the energy levels, the result oscillates with the duration of the sweep and converges much more slowly to the formula. The reason is that $|0\rangle$ contains a part of both levels at every finite time.

```diff
-    start, end = np.arctan2(GAP, -speed * HALF_TIME), np.arctan2(GAP, speed * HALF_TIME)
+    start, end = np.pi, 0.0
```

Output (12 s):

```text
speed    PathTube   exact
0.5 Δ²   0.01200    0.04321
1.0 Δ²   0.21603    0.20788
2.0 Δ²   0.47853    0.45594
5.0 Δ²   0.72535    0.73040
```

### A sweep back and forth

Two passages through the crossing interfere. Depending on the phase that the system collects between them, the excited state is reached with a probability between 0 and $4P(1 - P)$, and the exact column does not apply.

```diff
-        return speed * (t - HALF_TIME) / 2 * z + GAP / 2 * x
+        return speed * (HALF_TIME / 2 - abs(t - HALF_TIME)) / 2 * z + GAP / 2 * x

-    start, end = np.arctan2(GAP, -speed * HALF_TIME), np.arctan2(GAP, speed * HALF_TIME)
+    start = end = np.arctan2(GAP, -speed * HALF_TIME / 2)
```

Output (12 s):

```text
speed    PathTube   exact
0.5 Δ²   0.01306    0.04321
1.0 Δ²   0.62336    0.20788
2.0 Δ²   0.69177    0.45594
5.0 Δ²   0.03188    0.73040
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
