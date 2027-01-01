# Discrete time crystal

A crystal breaks the symmetry of space, because its atoms repeat only after a certain distance. A time crystal does the same with time: it is driven periodically and answers with twice the period. Random couplings keep the drive from heating it up. In 2021 a chain of 20 superconducting qubits showed this for all kinds of first states. This program runs the same circuit.

- System: qubits of a processor
- Lattice: chain
- Evolution: circuit
- Observable: correlation
- Size: 20 qubits
- Compared with: separate NumPy program
- Paper: [X. Mi et al., Time-crystalline eigenstate order on a quantum processor, Nature 601, 531 (2022)](https://doi.org/10.1038/s41586-021-04257-w)

## Model

Every cycle turns all qubits almost by $\pi$ about x and then applies random couplings and fields:

$$
U = \exp\left( -\frac{i}{2} \sum_i h_i Z_i \right) \exp\left( -\frac{i}{4} \sum_i \phi_i Z_i Z_{i+1} \right) \exp\left( -\frac{i}{2} \pi g \sum_i X_i \right)
$$

The angles are drawn once from $\phi_i \in [-1.5\pi, -0.5\pi]$ and $h_i \in [-\pi, \pi]$ and stay the same in all cycles. With $g = 1$ every cycle flips all spins, and the sign of the magnetization alternates. The question is whether this survives if $g$ is a little smaller.

## Observable

The measured value compares every qubit with its first value $s_i = \pm 1$ and averages over the chain:

$$
A(t) = \frac{1}{20} \sum_i s_i \, \langle Z_i(t) \rangle
$$

## Program

Complete, for `pip install pathtube` (0.1.4).

```python
import numpy as np
import pathtube as pt

QUBITS, CYCLES = 20, 40
first_state = [qubit % 2 for qubit in range(QUBITS)]

generator = np.random.default_rng(1)
couplings = generator.uniform(-1.5 * np.pi, -0.5 * np.pi, QUBITS - 1)
fields = generator.uniform(-np.pi, np.pi, QUBITS)

qubits = pt.Qubits(QUBITS)
signs = [1 - 2 * value for value in first_state]
alignment = sum(sign * z for sign, z in zip(signs, qubits.pauli_z)) / QUBITS


def cycle(strength):
    return ([pt.gates.rotation_x(i, np.pi * strength) for i in range(QUBITS)]
            + [pt.gates.rotation_zz(i, i + 1, couplings[i] / 2) for i in range(QUBITS - 1)]
            + [pt.gates.rotation_z(i, fields[i]) for i in range(QUBITS)])


def after(cycles, strength):
    circuit = pt.Circuit(cycles * cycle(strength))
    problem = pt.expectation(alignment, qubits.computational_basis_state(first_state), circuit)
    return problem.compute()


def exact(cycles, strength):
    """The same with the state written as a matrix, one half of the chain for the rows."""
    side = 2 ** (QUBITS // 2)
    angle = np.pi * strength / 2
    turn, half_turn = np.array([[np.cos(angle), -1j * np.sin(angle)]] * 2), np.eye(1)
    turn[1] = turn[1][::-1]
    for _ in range(QUBITS // 2):
        half_turn = np.kron(half_turn, turn)
    spins = [1 - 2 * ((np.arange(side ** 2) >> (QUBITS - 1 - i)) & 1) for i in range(QUBITS)]
    energy = sum(field * spin for field, spin in zip(fields, spins)) / 2
    energy = energy + sum(phi * a * b for phi, a, b in zip(couplings, spins, spins[1:])) / 4
    phases = np.exp(-1j * energy).reshape(side, side)
    state = np.zeros(side ** 2, complex)
    state[int("".join(map(str, first_state)), 2)] = 1
    state = state.reshape(side, side)
    for _ in range(cycles):
        state = phases * (half_turn @ state @ half_turn.T)
    aligned = sum(sign * spin for sign, spin in zip(signs, spins)) / QUBITS
    return np.abs(state.ravel()) ** 2 @ aligned


if __name__ == "__main__":
    print("cycles   g = 0.97   exact      g = 0.60   exact")
    for cycles in (1, 2, 9, 10, CYCLES - 1, CYCLES):
        values = [value for strength in (0.97, 0.60)
                  for value in (after(cycles, strength).value, exact(cycles, strength))]
        print(f"{cycles:2d}       {values[0]:+.4f}    {values[1]:+.4f}    {values[2]:+.4f}"
              f"    {values[3]:+.4f}")
```

## Output

Printed by this program in 14 s on a CPU.

```text
cycles   g = 0.97   exact      g = 0.60   exact
 1       -0.9956    -0.9956    -0.3090    -0.3090
 2       +0.9922    +0.9922    +0.1457    +0.1457
 9       -0.9442    -0.9442    -0.0142    -0.0142
10       +0.9377    +0.9377    +0.0217    +0.0217
39       -0.9232    -0.9232    -0.0071    -0.0071
40       +0.9194    +0.9194    +0.0101    +0.0101
```

## Why the result is right

The exact column is a separate NumPy program. It writes the state of the 20 qubits as a matrix with 1024 rows and turns ten qubits at once, so it shares the circuit and the random angles with PathTube, and no code. The two agree in all digits, because PathTube also follows the complete state here and its estimated error is 0.

At $g = 0.97$ the sign still alternates after 40 cycles, and at $g = 0.60$ the memory is lost after a few. The paper finds the transition between the two kinds of behaviour between $g = 0.83$ and $0.88$.

## Variations

A few changed lines turn the program above into one for a related question. Every variation was run, and its output is shown.

### Another first state

In a time crystal every first state shows the alternation, and not only a few special ones. This one is among the states of the experiment.

```diff
-first_state = [qubit % 2 for qubit in range(QUBITS)]
+first_state = [int(value) for value in "00111000010011001111"]
```

Output (15 s):

```text
cycles   g = 0.97   exact      g = 0.60   exact
 1       -0.9956    -0.9956    -0.3090    -0.3090
 2       +0.9933    +0.9933    +0.1554    +0.1554
 9       -0.9684    -0.9684    -0.0433    -0.0433
10       +0.9659    +0.9659    +0.0461    +0.0461
39       -0.9616    -0.9616    -0.0134    -0.0134
40       +0.9626    +0.9626    +0.0131    +0.0131
```

### Equal couplings

This is the second case of the experiment, in which all $\phi_i$ are equal to $-0.4$ and the fields remain random. The irregular first state loses most of its magnetization, and 0.37 is left after 40 cycles. With random couplings the same state keeps 0.96. The regular first state of the program hides the difference, because it would keep 0.92 with equal couplings as well, and for this reason the experiment compares many first states.

```diff
-first_state = [qubit % 2 for qubit in range(QUBITS)]
+first_state = [int(value) for value in "00111000010011001111"]

-couplings = generator.uniform(-1.5 * np.pi, -0.5 * np.pi, QUBITS - 1)
+couplings = np.full(QUBITS - 1, -0.4)
```

Output (15 s):

```text
cycles   g = 0.97   exact      g = 0.60   exact
 1       -0.9956    -0.9956    -0.3090    -0.3090
 2       +0.9903    +0.9903    -0.0043    -0.0043
 9       -0.8454    -0.8454    -0.0305    -0.0305
10       +0.8225    +0.8225    +0.5258    +0.5258
39       -0.3652    -0.3652    +0.0247    +0.0247
40       +0.3660    +0.3660    +0.1583    +0.1583
```

## Citation

The paper about PathTube: Hao Zhang and Matthew Otten, Simulating quantum processors at both extremes of Feynman path spreading, [arXiv:2612.44801](https://arxiv.org/abs/2612.44801) (2026).
