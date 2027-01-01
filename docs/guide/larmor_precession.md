# Larmor precession

A spin that points at an angle to a magnetic field does not align with it. It turns around the direction of the field at the Larmor frequency, and its component along the field stays the same. This program computes all three components and compares them with the motion of a classical magnetic moment.

- System: a single spin
- Lattice: none
- Evolution: constant Hamiltonian
- Observable: single site
- Size: 1 spin
- Compared with: exact formula

## Model

With $\hbar = 1$ and a gyromagnetic ratio of 1, the energy of the spin $\mathbf{S} = (X, Y, Z)/2$ in the field $\mathbf{B}$ is

$$
H = -\mathbf{B} \cdot \mathbf{S}
$$

At the start the spin lies in the plane of $x$ and $z$, at the angle $\alpha$ to the $z$ axis.

## Observable

All three components of the spin are measured:

$$
\langle S_x \rangle = \frac{\langle X \rangle}{2}, \qquad \langle S_y \rangle = \frac{\langle Y \rangle}{2}, \qquad \langle S_z \rangle = \frac{\langle Z \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

FIELD = np.array([0.0, 0.0, 1.0])
ANGLE = np.pi / 3
PERIOD = 2 * np.pi / np.linalg.norm(FIELD)

qubits = pt.Qubits(1)
spin = [pauli[0] / 2 for pauli in (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z)]
start = qubits.product_state([[np.cos(ANGLE / 2), np.sin(ANGLE / 2)]])


def components(time):
    """The expectation values of the three components of the spin."""
    hamiltonian = -sum(FIELD[axis] * spin[axis] for axis in range(3))
    evolution = pt.time_evolution(hamiltonian, time)
    return [pt.expectation(spin[axis], start, evolution).compute().value for axis in range(3)]


def exact(time):
    """A classical vector that turns around the field, clockwise as seen from its tip."""
    vector = np.array([np.sin(ANGLE), 0, np.cos(ANGLE)]) / 2
    axis, angle = FIELD / np.linalg.norm(FIELD), -np.linalg.norm(FIELD) * time
    along = axis * (axis @ vector)
    return along + np.cos(angle) * (vector - along) + np.sin(angle) * np.cross(axis, vector)


if __name__ == "__main__":
    print("time     S_x     S_y     S_z       exact")
    for fraction in (0.0, 0.125, 0.25, 0.5, 1.0):
        values = [*components(fraction * PERIOD), *exact(fraction * PERIOD)]
        print(f"{fraction:.3f} T" + "{:7.3f} {:7.3f} {:7.3f}   {:7.3f} {:7.3f} {:7.3f}".format(
            *np.round(values, 6) + 0.0))
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
time     S_x     S_y     S_z       exact
0.000 T  0.433   0.000   0.250     0.433   0.000   0.250
0.125 T  0.306  -0.306   0.250     0.306  -0.306   0.250
0.250 T  0.000  -0.433   0.250     0.000  -0.433   0.250
0.500 T -0.433   0.000   0.250    -0.433   0.000   0.250
1.000 T  0.433   0.000   0.250     0.433   0.000   0.250
```

## Why the result is right

The expectation values of the three components obey the equation of a classical magnetic moment:

$$
\frac{d \langle \mathbf{S} \rangle}{dt} = \langle \mathbf{S} \rangle \times \mathbf{B}
$$

The function `exact` solves it by turning a vector in space, without any wave function. All values agree to three digits.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Field in another direction

The spin turns around any field in the same way. Here the field lies between the $x$ and the $z$ axis.

```diff
-FIELD = np.array([0.0, 0.0, 1.0])
+FIELD = np.array([1.0, 0.0, 1.0])
```

Output (less than 1 s):

```text
time     S_x     S_y     S_z       exact
0.000 T  0.433   0.000   0.250     0.433   0.000   0.250
0.125 T  0.406  -0.092   0.277     0.406  -0.092   0.277
0.250 T  0.342  -0.129   0.342     0.342  -0.129   0.342
0.500 T  0.250   0.000   0.433     0.250   0.000   0.433
1.000 T  0.433   0.000   0.250     0.433   0.000   0.250
```

### Field that is switched on slowly

A Hamiltonian that changes in time is a function of the time. In a field that grows from 0 to its full value, the spin has turned by the average field times the time.

```diff
-    evolution = pt.time_evolution(hamiltonian, time)
+    if time == 0:
+        return exact(0.0)
+    evolution = pt.time_evolution(lambda t: t / time * hamiltonian, time, time_step=time / 50)

-    axis, angle = FIELD / np.linalg.norm(FIELD), -np.linalg.norm(FIELD) * time
+    axis, angle = FIELD / np.linalg.norm(FIELD), -np.linalg.norm(FIELD) * time / 2
```

Output (less than 1 s):

```text
time     S_x     S_y     S_z       exact
0.000 T  0.433   0.000   0.250     0.433   0.000   0.250
0.125 T  0.400  -0.166   0.250     0.400  -0.166   0.250
0.250 T  0.306  -0.306   0.250     0.306  -0.306   0.250
0.500 T  0.000  -0.433   0.250     0.000  -0.433   0.250
1.000 T -0.433   0.000   0.250    -0.433   0.000   0.250
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
