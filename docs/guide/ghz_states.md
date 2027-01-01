# Bell and GHZ states

One gate puts a qubit into a superposition of 0 and 1, and a row of controlled-NOT gates copies the bit to all other qubits. In the GHZ state that results, every single qubit looks random, and still all of them agree. This program builds the state on 20 qubits and measures one qubit, a pair, and all of them together.

- System: qubits of a processor
- Lattice: chain
- Evolution: circuit
- Observable: product of many sites
- Size: 20 qubits
- Compared with: exact formula

## Model

The circuit has one Hadamard gate and then a controlled-NOT gate from every qubit to the next. It prepares

$$
|\mathrm{GHZ}\rangle = \frac{1}{\sqrt 2} \left( |00\ldots0\rangle + |11\ldots1\rangle \right)
$$

For two qubits this is a Bell state. If every qubit is then turned about the z axis by an angle $\varphi$, the second part gains the phase $N\varphi$ relative to the first one.

## Observable

Only a product over all $N$ qubits sees the phase $N\varphi$. A single qubit looks completely random:

$$
\langle X_1 X_2 \cdots X_N \rangle = \cos N\varphi, \qquad \langle Z_i \rangle = 0
$$

Sensors that use entangled atoms rest on this formula, because the signal changes $N$ times as fast as that of a single atom.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
from math import cos, prod

import pathtube as pt

QUBITS = 20

qubits = pt.Qubits(QUBITS)
x, z = qubits.pauli_x, qubits.pauli_z
all_x = prod(x)                               # X on every qubit

prepare = [pt.gates.hadamard(0)]
prepare += [pt.gates.controlled_not(qubit, qubit + 1) for qubit in range(QUBITS - 1)]


def measure(observable, angle=0.0):
    """In the GHZ state, after every qubit was turned about z by this angle."""
    turns = [pt.gates.rotation_z(qubit, angle) for qubit in range(QUBITS)]
    circuit = pt.Circuit(prepare + turns)
    return pt.expectation(observable, qubits.all_zeros(), circuit).compute().value


def exact(angle):
    """The product of all X."""
    return cos(QUBITS * angle)


if __name__ == "__main__":
    first, last = 0, QUBITS - 1
    print(f"one qubit        <Z>   {measure(z[first]):+.6f}")
    print(f"first and last   <ZZ>  {measure(z[first] * z[last]):+.6f}")
    print(f"first and last   <XX>  {measure(x[first] * x[last]):+.6f}")
    print("angle            <X...X>    exact")
    for angle in (0.0, 0.05, 0.1, 0.15):
        print(f"{angle:.2f}             {measure(all_x, angle):+.6f}   {exact(angle):+.6f}")
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
one qubit        <Z>   +0.000000
first and last   <ZZ>  +1.000000
first and last   <XX>  +0.000000
angle            <X...X>    exact
0.00             +1.000000   +1.000000
0.05             +0.540302   +0.540302
0.10             -0.416147   -0.416147
0.15             -0.989992   -0.989992
```

## Why the result is right

The state can be written down by hand, and gives $\langle Z \rangle = 0$, $\langle ZZ \rangle = 1$, and $\cos N\varphi$ for the product of all $X$. The formula shares the circuit with the program, but none of its matrices. PathTube keeps the complete state of 20 qubits here, and all values agree to six digits.

The product $\langle X X \rangle$ of only two qubits vanishes. Without the other 18, a pair is an ordinary mixture of 00 and 11, with correlations but without entanglement. For a Bell state, which has no other qubits, the same product is 1.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### A Bell state

Two qubits are enough for the smallest case. Now $\langle XX \rangle = 1$ as well, and the first and the last qubit are the two halves of an entangled pair.

```diff
-QUBITS = 20
+QUBITS = 2
```

Output (less than 1 s):

```text
one qubit        <Z>   +0.000000
first and last   <ZZ>  +1.000000
first and last   <XX>  +1.000000
angle            <X...X>    exact
0.00             +1.000000   +1.000000
0.05             +0.995004   +0.995004
0.10             +0.980067   +0.980067
0.15             +0.955336   +0.955336
```

### Sixty qubits

A complete state of 60 qubits does not fit into any memory. Only two configurations carry weight in this circuit, and the default method follows these without any change to the program.

```diff
-QUBITS = 20
+QUBITS = 60
```

Output (less than 1 s):

```text
one qubit        <Z>   +0.000000
first and last   <ZZ>  +1.000000
first and last   <XX>  +0.000000
angle            <X...X>    exact
0.00             +1.000000   +1.000000
0.05             -0.989992   -0.989992
0.10             +0.960170   +0.960170
0.15             -0.911130   -0.911130
```

### A partial superposition

If the first gate turns the qubit by $\theta$ and not by $\pi/2$, the two parts have different weights. One qubit then shows $\cos\theta$, and the product of all $X$ is $\sin\theta \cos N\varphi$. For $\theta = \pi/3$ these are 0.5 and $0.866 \cos N\varphi$.

```diff
-prepare = [pt.gates.hadamard(0)]
+THETA = 3.141592653589793 / 3
+prepare = [pt.gates.rotation_y(0, THETA)]

-    return cos(QUBITS * angle)
+    return sin(THETA) * cos(QUBITS * angle)

-from math import cos, prod
+from math import cos, prod, sin
```

Output (less than 1 s):

```text
one qubit        <Z>   +0.500000
first and last   <ZZ>  +1.000000
first and last   <XX>  +0.000000
angle            <X...X>    exact
0.00             +0.866025   +0.866025
0.05             +0.467916   +0.467916
0.10             -0.360394   -0.360394
0.15             -0.857359   -0.857359
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
