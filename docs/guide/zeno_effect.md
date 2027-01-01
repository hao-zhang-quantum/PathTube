# Quantum Zeno effect

A pulse turns a spin from $|0\rangle$ to $|1\rangle$. If the spin is measured on the way, it is found in $|0\rangle$ with a high probability and has to start again. This program computes how the probability of staying in $|0\rangle$ grows with the number of measurements.

- System: a single spin
- Lattice: star
- Evolution: circuit
- Observable: single site
- Size: up to 33 qubits
- Compared with: exact formula

## Model

The pulse is divided into $n$ equal parts, each of which turns the spin by the angle $\pi/n$ around the $x$ axis. A measurement follows after each part.

A measurement copies the result onto a pointer that nobody touches afterwards. Here every measurement is a CNOT gate from the spin onto a fresh qubit in $|0\rangle$. The expectation values of the spin are then those that remain after averaging over all results.

With 32 measurements the state of the 33 qubits has $2^{32}$ amplitudes that are not 0. PathTube keeps the 1024 configurations that contribute most.

## Observable

The measured value is the probability that the spin is still in $|0\rangle$ at the end:

$$
P_0 = \frac{1 + \langle Z \rangle}{2}
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

PULSE = np.pi


def unchanged(measurements):
    """The probability of finding the spin in |0> after the pulse."""
    qubits = pt.Qubits(1 + measurements)                                 # the spin and the pointers
    gates = []
    for pointer in range(1, 1 + measurements):
        gates.append(pt.gates.rotation_x(0, PULSE / measurements))
        gates.append(pt.gates.controlled_not(0, pointer))
    in_zero = (1 + qubits.pauli_z[0]) / 2
    return pt.expectation(in_zero, qubits.all_zeros(), pt.Circuit(gates)).compute(target_error=1e-3)


def exact(measurements):
    return (1 + np.cos(PULSE / measurements) ** measurements) / 2


if __name__ == "__main__":
    print("measurements   still in |0>   estimated error   exact")
    for measurements in (1, 2, 4, 8, 16, 32):
        result = unchanged(measurements)
        print(f"{measurements:7d}        {abs(result.value):.4f}         {result.estimated_error:.0e}             "
              f"{exact(measurements):.4f}")
```

## Output

Printed by this program in less than 1 s on a CPU.

```text
measurements   still in |0>   estimated error   exact
      1        0.0000         0e+00             0.0000
      2        0.5000         0e+00             0.5000
      4        0.6250         0e+00             0.6250
      8        0.7654         0e+00             0.7654
     16        0.8666         0e+00             0.8666
     32        0.9285         8e-04             0.9284
```

## Why the result is right

A measurement along $z$ leaves the $z$ component of the spin as it is and removes the other two. Each part of the pulse multiplies the $z$ component by $\cos(\pi/n)$:

$$
P_0 = \frac{1}{2} \left( 1 + \cos^n \frac{\pi}{n} \right) \approx 1 - \frac{\pi^2}{4n}
$$

The formula contains no pointers, so it tests all gates of the program. It also shows that the spin does not move at all in the limit of many measurements.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Weaker measurements

A pointer that is turned by less than half a turn records only a part of the result. The other components of the spin survive each measurement with the factor $\cos(s/2)$ for the strength $s$, and the formula becomes a loop over the two components. Weak measurements scramble less, so more configurations contribute, and the list ends at 24 measurements.

```diff
-PULSE = np.pi
+PULSE, STRENGTH = np.pi, np.pi / 4
+weak = np.eye(4, dtype=complex)                                          # turns the pointer if the spin is |1>
+weak[2:, 2:] = [[np.cos(STRENGTH / 2), -np.sin(STRENGTH / 2)],
+                [np.sin(STRENGTH / 2), np.cos(STRENGTH / 2)]]

-        gates.append(pt.gates.controlled_not(0, pointer))
+        gates.append(pt.gates.unitary(weak, 0, pointer))

-    return (1 + np.cos(PULSE / measurements) ** measurements) / 2
+    along_z, across, angle = 1.0, 0.0, PULSE / measurements
+    for _ in range(measurements):
+        along_z, across = (along_z * np.cos(angle) - across * np.sin(angle),
+                           (along_z * np.sin(angle) + across * np.cos(angle)) * np.cos(STRENGTH / 2))
+    return (1 + along_z) / 2

-    for measurements in (1, 2, 4, 8, 16, 32):
+    for measurements in (1, 2, 4, 8, 16, 24):
```

Output (less than 1 s):

```text
measurements   still in |0>   estimated error   exact
      1        0.0000         0e+00             0.0000
      2        0.0381         0e+00             0.0381
      4        0.0733         0e+00             0.0733
      8        0.1363         0e+00             0.1363
     16        0.2386         0e+00             0.2386
     24        0.3176         0e+00             0.3176
```

### Measurements that move the spin

Without any pulse, measurements alone can turn the spin. Each of them is made along a direction that is turned a little further than the last one, and the spin follows.

```diff
-        gates.append(pt.gates.rotation_x(0, PULSE / measurements))
-        gates.append(pt.gates.controlled_not(0, pointer))
+        direction = PULSE * pointer / measurements
+        gates.append(pt.gates.rotation_x(0, -direction))
+        gates.append(pt.gates.controlled_not(0, pointer))
+        gates.append(pt.gates.rotation_x(0, direction))

-    return (1 + np.cos(PULSE / measurements) ** measurements) / 2
+    return (1 - np.cos(PULSE / measurements) ** measurements) / 2
```

Output (less than 1 s):

```text
measurements   still in |0>   estimated error   exact
      1        1.0000         0e+00             1.0000
      2        0.5000         0e+00             0.5000
      4        0.3750         0e+00             0.3750
      8        0.2346         0e+00             0.2346
     16        0.1334         0e+00             0.1334
     32        0.0715         9e-04             0.0716
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
