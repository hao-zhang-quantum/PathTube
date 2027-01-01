# Adiabatic turning and the Berry phase

A magnetic field turns once around a cone and is back at its first direction. If it turns slowly, the spin follows it, which is the adiabatic theorem. The state then has an additional phase that depends only on the cone, and a second spin makes this phase visible.

- System: two spins
- Lattice: none
- Evolution: time-dependent Hamiltonian
- Observable: single site
- Size: 2 spins
- Compared with: exact formula

## Model

The field has the strength $B$ and the angle $\theta$ to the $z$ axis, and its direction $\mathbf{n}(t)$ turns around this axis once in the time $T$. The spin starts along the field. After a slow turn its state has the Berry phase $\gamma$, which is half the solid angle of the cone:

$$
H(t) = -\frac{B}{2} \, \mathbf{n}(t) \cdot (X, Y, Z), \qquad \gamma = \mp \pi (1 - \cos\theta)
$$

The sign belongs to the two directions of the turn. A phase is visible only in an interference. So a second spin, the pointer, decides the direction: the field turns to the left if the pointer is $|0\rangle$ and to the right if it is $|1\rangle$. The term with $Y$ then contains the $Z$ of the pointer. The pointer starts in the sum of both states.

## Observable

The phase from the energy is the same for both directions. After one slow turn, the pointer therefore shows the difference of the two Berry phases:

$$
\langle X_{\mathrm{pointer}} \rangle = \cos(2\gamma)
$$

The second value is the probability that the spin still points along the field, which is 1 for a slow turn:

$$
P_{\mathrm{along}} = \frac{1 + \langle \mathbf{n} \cdot (X, Y, Z) \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

FIELD, CONE = 1.0, np.pi / 4

qubits = pt.Qubits(2)                                                    # the pointer and the spin
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
start = qubits.product_state([[np.sqrt(0.5), np.sqrt(0.5)], [np.cos(CONE / 2), np.sin(CONE / 2)]])
along_the_field = np.sin(CONE) * x[1] + np.cos(CONE) * z[1]              # at the start and at the end


def one_turn(duration):
    """Interference signal, and probability that the spin is still along the field."""
    def hamiltonian(time):
        angle = 2 * np.pi * time / duration
        return -FIELD / 2 * (np.cos(CONE) * z[1] + np.sin(CONE) * np.cos(angle) * x[1]
                             + np.sin(CONE) * np.sin(angle) * z[0] * y[1])

    evolution = pt.time_evolution(hamiltonian, duration, time_step=0.05 / FIELD)
    return [pt.expectation(observable, start, evolution).compute(target_error=2e-3).value
            for observable in (x[0], (1 + along_the_field) / 2)]


def exact(duration):
    """From the frame that turns with the field, in which the Hamiltonian is constant."""
    spin = np.array([np.cos(CONE / 2), np.sin(CONE / 2)])
    final = []
    for direction in (1, -1):
        sideways = FIELD / 2 * np.sin(CONE)
        upwards = FIELD / 2 * np.cos(CONE) + direction * np.pi / duration
        angle = np.hypot(sideways, upwards) * duration
        turn = np.array([[upwards, sideways], [sideways, -upwards]]) * duration / angle
        final.append(np.cos(angle) * spin + 1j * np.sin(angle) * turn @ spin)
    return np.vdot(*final).real, np.mean(abs(np.array(final) @ spin) ** 2)


if __name__ == "__main__":
    print("B T/2pi   along the field   exact     interference   exact")
    for turns in (0.5, 2, 8, 20):
        duration = 2 * np.pi * turns / FIELD
        (signal, along), (exact_signal, exact_along) = one_turn(duration), exact(duration)
        print(f"{turns:5.1f}       {along:.4f}          {exact_along:.4f}    "
              f"{signal:7.4f}       {exact_signal:7.4f}")
    print(f"Berry phase, for a very slow turn            {np.cos(2 * np.pi * (1 - np.cos(CONE))):7.4f}")
```

## Output

Printed by this program in 14 s on a CPU.

```text
B T/2pi   along the field   exact     interference   exact
  0.5       0.6353          0.6354     0.7202        0.7200
  2.0       0.8745          0.8744    -0.3634       -0.3634
  8.0       0.9948          0.9948    -0.2732       -0.2730
 20.0       0.9992          0.9992    -0.2675       -0.2673
Berry phase, for a very slow turn            -0.2663
```

## Why the result is right

In the frame that turns with the field the Hamiltonian is constant, and the evolution is a single rotation. This gives the exact columns for every duration, without time steps and without a pointer.

The last line is the limit of a slow turn. The time $T$ has dropped out of it, and only the cone remains. The phase from the energy grows with $T$ and is larger than 60 for the slowest turn in the table, so a small difference between the two directions would already change the signal.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Wider cone

For a field in the plane perpendicular to the axis the solid angle is that of a half sphere. The Berry phase is then $\pi$, and the two directions interfere as if the field had not turned.

```diff
-FIELD, CONE = 1.0, np.pi / 4
+FIELD, CONE = 1.0, np.pi / 2
```

Output (22 s):

```text
B T/2pi   along the field   exact     interference   exact
  0.5       0.8953          0.8949     0.7906        0.7899
  2.0       0.9087          0.9087     0.8175        0.8175
  8.0       0.9994          0.9994     0.9988        0.9988
 20.0       1.0000          1.0000     1.0000        1.0000
Berry phase, for a very slow turn             1.0000
```

### Stronger field

The theorem asks for a turn that is slow compared with the precession in the field. In a field that is four times stronger the same durations are four times slower.

```diff
-FIELD, CONE = 1.0, np.pi / 4
+FIELD, CONE = 4.0, np.pi / 4

-        duration = 2 * np.pi * turns / FIELD
+        duration = 2 * np.pi * turns

-    print("B T/2pi   along the field   exact     interference   exact")
+    print("  T/2pi   along the field   exact     interference   exact")

-    for turns in (0.5, 2, 8, 20):
+    for turns in (0.5, 2, 8):
```

Output (20 s):

```text
  T/2pi   along the field   exact     interference   exact
  0.5       0.8745          0.8744    -0.3634       -0.3634
  2.0       0.9948          0.9948    -0.2732       -0.2730
  8.0       0.9997          0.9997    -0.2668       -0.2667
Berry phase, for a very slow turn            -0.2663
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
