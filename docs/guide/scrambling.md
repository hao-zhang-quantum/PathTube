# Scrambling of quantum information

If one qubit of a large circuit is disturbed, the disturbance spreads until no single qubit shows it any more. This is called scrambling and also describes how black holes hide information. An experiment on a superconducting processor followed it in 2021 with an echo: run a random circuit, flip one qubit, run the circuit backwards, and look at another qubit. This program follows the same echo on 16 qubits.

- System: qubits of a processor
- Lattice: square
- Evolution: circuit
- Observable: out-of-time-order correlator
- Size: 16 qubits
- Compared with: separate NumPy program
- Paper: [X. Mi et al., Information scrambling in quantum circuits, Science 374, 1479 (2021)](https://doi.org/10.1126/science.abg5029)

## Model

Each cycle of the circuit $U$ applies a random root of X, Y, $(X+Y)/\sqrt 2$ or $(X-Y)/\sqrt 2$ to every qubit, and then an iSWAP gate to one of four groups of bonds.

## Observable

The out-of-time-order correlator compares two orders of the flip $X_b$ and the measurement $Z_m$:

$$
C = \langle X_b(t) \, Z_m \, X_b(t) \, Z_m \rangle, \qquad X_b(t) = U^\dagger X_b \, U
$$

As long as the flip has not reached the measured qubit, the two commute and $C = 1$. After complete scrambling the average over random circuits goes to 0.

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

SIDE, MEASURED, FLIPPED = 4, 5, 10
CIRCUITS = 40

lattice = pt.SquareLattice(SIDE, SIDE)
qubits = pt.Qubits(lattice)
AXES = [(1, 0), (0, 1), (np.sqrt(0.5), np.sqrt(0.5)), (np.sqrt(0.5), -np.sqrt(0.5))]
ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])


def random_gates(cycles, seed):
    """The circuit as a list of matrices and the qubits that they act on."""
    generator, gates, last = np.random.default_rng(seed), [], np.full(len(lattice), -1)
    for cycle in range(cycles):
        # Never the same root twice in a row on a qubit
        last = ((last + generator.integers(1, 4, len(lattice))) % 4 if cycle
                else generator.integers(4, size=len(lattice)))
        for qubit, choice in enumerate(last):
            a, b = AXES[choice]
            gates.append((np.array([[1, -1j * a - b], [-1j * a + b, 1]]) / np.sqrt(2), (qubit,)))
        for i, j in lattice.bonds:
            row, column = lattice.position(i)
            place = column if j == i + 1 else row
            if (j == i + 1) == (cycle % 2 == 0) and place % 2 == cycle // 2 % 2:
                gates.append((ISWAP, (i, j)))
    return gates


def correlator(cycles, seed):
    circuit = pt.Circuit([pt.gates.unitary(matrix, *places)
                          for matrix, places in random_gates(cycles, seed)])
    return pt.otoc(circuit, butterfly_operator=qubits.pauli_x[FLIPPED],
                   measured_operator=qubits.pauli_z[MEASURED], initial_state=qubits.all_zeros())


def exact(cycles, seed):
    """The same with a complete state vector in NumPy."""
    def apply(state, matrix, places):
        size = len(places)
        state = np.tensordot(matrix.reshape((2,) * 2 * size), state, (range(size, 2 * size), places))
        return np.moveaxis(state, range(size), places)

    state = np.zeros((2,) * len(lattice), complex)
    state[(0,) * len(lattice)] = 1
    gates = random_gates(cycles, seed)
    for matrix, places in gates:
        state = apply(state, matrix, places)
    state = np.flip(state, FLIPPED)
    for matrix, places in reversed(gates):
        state = apply(state, matrix.conj().T, places)
    up, down = np.moveaxis(np.abs(state) ** 2, MEASURED, 0)
    return up.sum() - down.sum()


if __name__ == "__main__":
    print(f"cycles   average over {CIRCUITS} circuits   first circuit   exact")
    for cycles in (2, 4, 6, 8, 12):
        values = [correlator(cycles, seed).compute().value for seed in range(CIRCUITS)]
        first, reference = round(values[0], 6) + 0.0, round(exact(cycles, 0), 6) + 0.0
        print(f"{cycles:2d}       {np.mean(values):+.4f}                    {first:+.6f}"
              f"       {reference:+.6f}")
```

## Output

Printed by this program in 4 s on a CPU.

```text
cycles   average over 40 circuits   first circuit   exact
 2       +1.0000                    +1.000000       +1.000000
 4       -0.5250                    -1.000000       -1.000000
 6       -0.5750                    +0.000000       +0.000000
 8       -0.0105                    +0.000000       +0.000000
12       +0.0001                    +0.003040       +0.003040
```

## Why the result is right

The exact column writes the state of all 16 qubits as a NumPy array and applies the matrices of the gates one after the other. It shares the list of gates with PathTube, but not the code that applies them. The estimated error of PathTube is 0 here, because it also follows a complete state after removing the gates that cancel in the echo.

Without the last two of the four roots every gate is a Clifford gate, and $C$ is exactly $+1$ or $-1$. The experiment used such circuits to calibrate its results, and the test of this page contains one.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Fractional gates

With the square root of the iSWAP gate the disturbance is weak when it arrives and grows inside its light cone, so that the correlator falls more slowly.

```diff
-ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])
+HALF = np.sqrt(0.5)
+ISWAP = np.array([[1, 0, 0, 0], [0, HALF, 1j * HALF, 0], [0, 1j * HALF, HALF, 0], [0, 0, 0, 1]])
```

Output (3 s):

```text
cycles   average over 40 circuits   first circuit   exact
 2       +1.0000                    +1.000000       +1.000000
 4       +0.6243                    +0.631096       +0.631096
 6       +0.6205                    +0.674509       +0.674509
 8       +0.2476                    +0.332156       +0.332156
12       +0.0920                    +0.121970       +0.121970
```

### 49 qubits

Gates outside the light cones of the two qubits cancel in the echo, so that a few cycles on a larger processor need no more than the same cycles on a small one. The exact column cannot store a state of this size.

```diff
-SIDE, MEASURED, FLIPPED = 4, 5, 10
+SIDE, MEASURED, FLIPPED = 7, 24, 25

-    for cycles in (2, 4, 6, 8, 12):
+    for cycles in (1, 2, 3, 4):

-        first, reference = round(values[0], 6) + 0.0, round(exact(cycles, 0), 6) + 0.0
-        print(f"{cycles:2d}       {np.mean(values):+.4f}                    {first:+.6f}"
-              f"       {reference:+.6f}")
+        print(f"{cycles:2d}       {np.mean(values):+.4f}"
+              f"                    {round(values[0], 6) + 0.0:+.6f}       -")
```

Output (less than 1 s):

```text
cycles   average over 40 circuits   first circuit   exact
 1       +1.0000                    +1.000000       -
 2       +1.0000                    +1.000000       -
 3       -0.0250                    +0.000000       -
 4       +0.0500                    -1.000000       -
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
