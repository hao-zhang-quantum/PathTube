# Quantum chaos in dual-unitary circuits

Exact results for chaotic circuits are rare. The gates of a dual-unitary circuit remain unitary when space and time change places, and some of its correlation functions can therefore be computed exactly. A signal that starts on one qubit travels along the edge of the light cone and is found nowhere else. An experiment on 91 qubits used this to test a processor. This program computes the same signal on the same circuit, at and away from the solvable point.

- System: qubits of a processor
- Lattice: chain
- Evolution: circuit
- Observable: single site
- Size: 91 qubits
- Compared with: exact formula
- Paper: [L. E. Fischer et al., Dynamical simulations of many-body quantum chaos on a quantum computer, Nature Physics 22, 302 (2026)](https://doi.org/10.1038/s41567-025-03144-9)

## Model

Two-qubit gates act on the even bonds of a chain in one step and on the odd bonds in the next. Each gate is made of the terms of a kicked Ising model:

$$
U = e^{-i h Z_1} \, e^{-i J Z_1 Z_2} \, e^{-i b (X_1 + X_2)} \, e^{-i J Z_1 Z_2} \, e^{-i h Z_1}
$$

It is dual-unitary for $J = b = \pi/4$ and any field $h$. Qubit 0 starts in the state $|+\rangle$, and all others in Bell pairs, which look completely random to any gate that touches only one of the two.

## Observable

The signal is the expectation value of $X$ on the qubit $n$ after $t$ steps. At the solvable point it is known exactly:

$$
\langle X_n(t) \rangle = \begin{cases} \cos(2h)^t & n = t \\ 0 & n \neq t \end{cases}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1

X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])


def exponential(angle, product):
    """exp(-i angle P) for a product P of Pauli matrices."""
    return np.cos(angle) * np.eye(len(product)) - 1j * np.sin(angle) * product


def circuit(steps):
    field = np.kron(exponential(FIELD, Z), np.eye(2))
    ising = exponential(COUPLING, np.kron(Z, Z))
    kicks = np.kron(exponential(KICK, X), exponential(KICK, X))
    matrix = field @ ising @ kicks @ ising @ field

    gates = [pt.gates.hadamard(0)]
    for first in range(1, QUBITS - 1, 2):
        gates += [pt.gates.hadamard(first), pt.gates.controlled_not(first, first + 1)]
    for step in range(steps):
        gates += [pt.gates.unitary(matrix, first, first + 1)
                  for first in range(step % 2, QUBITS - 1, 2)]
    return pt.Circuit(gates)


def signal(qubit, steps):
    """The expectation value of X on this qubit."""
    qubits = pt.Qubits(QUBITS)
    return pt.expectation(qubits.pauli_x[qubit], qubits.all_zeros(), circuit(steps))


if __name__ == "__main__":
    print("steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside")
    for steps in (1, 3, 6, 9, 12):
        needed = signal(steps, steps).simulation_plan().active_qubits
        edge = signal(steps, steps).compute()
        inside = signal(steps - 1, steps).compute()
        formula = np.cos(2 * FIELD) ** steps
        print(f"{steps:<7} {needed:<20} {edge.value:+.6f}     {formula:+.6f}   {inside.value:+.6f}")
```

## Output

Printed by this program in 2 s on a CPU.

```text
steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside
1       3                    +0.980067     +0.980067   +0.000000
3       7                    +0.941384     +0.941384   -0.000000
6       13                   +0.886204     +0.886204   +0.000000
9       19                   +0.834258     +0.834258   +0.000000
12      25                   +0.785357     +0.785357   +0.000000
```

## Why the result is right

The formula is Eq. (2) of the paper. It follows from drawing the circuit as a diagram and removing gates from all four sides, and shares only the definition of the gates with this program. All five values on the edge agree with it to six digits, and the signal inside vanishes.

PathTube keeps the complete state of the qubits that influence the measured one, so the estimated error is 0. Their number grows by about two with every step, and twelve steps fit into the default memory of 4 GB. The experiment goes up to 45 steps, where far too many qubits matter for a complete state.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Kick away from the solvable point

The experiment also varies $b$, where no formula exists. The signal leaves the edge of the light cone, and the Bell pairs produce a value of their own even on qubits outside of it.

```diff
-QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1
+QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4 + 0.1, 0.1
```

Output (3 s):

```text
steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside
1       3                    +0.941384     +0.980067   -0.045753
3       7                    +0.796129     +0.941384   -0.081208
6       13                   +0.569537     +0.886204   -0.177441
9       19                   +0.427352     +0.834258   -0.213305
12      25                   +0.379908     +0.785357   -0.165494
```

### No field

The field $h$ sets how fast the signal fades. At $h = 0$ all gates are Clifford gates, and it does not fade at all.

```diff
-QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1
+QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.0
```

Output (2 s):

```text
steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside
1       3                    +1.000000     +1.000000   +0.000000
3       7                    +1.000000     +1.000000   -0.000000
6       13                   +1.000000     +1.000000   -0.000000
9       19                   +1.000000     +1.000000   -0.000000
12      25                   +1.000000     +1.000000   -0.000000
```

### Random gates

Any unitary $4 \times 4$ matrix can take the place of the kicked Ising gate. A random one has no solvable point, and the formula no longer applies.

```diff
-    matrix = field @ ising @ kicks @ ising @ field
+    generator = np.random.default_rng(3)
+    real, imaginary = generator.normal(size=(2, 4, 4))
+    matrix, _ = np.linalg.qr(real + 1j * imaginary)
```

Output (3 s):

```text
steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside
1       3                    -0.344197     +0.980067   +0.100704
3       7                    +0.153504     +0.941384   -0.049330
6       13                   +0.025997     +0.886204   -0.015270
9       19                   +0.007737     +0.834258   +0.000148
12      25                   +0.002499     +0.785357   +0.002943
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
