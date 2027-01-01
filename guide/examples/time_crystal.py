# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Discrete time crystal"
# level = "landmark"
# summary = "Twenty qubits that repeat only after two periods of their drive, as on a superconducting processor in 2021."
# find = "a periodic drive or a Floquet circuit with random angles"
# system = "qubits of a processor"
# lattice = "chain"
# evolution = "circuit"
# observable = "correlation"
# reference = "separate NumPy program"
# size = "20 qubits"
# caption = '(a) Magnetization of every qubit after each cycle, compared with its first value. (b) The average over all qubits. For $g = 1$ every cycle would flip all spins exactly.'
# paper = "X. Mi et al., Time-crystalline eigenstate order on a quantum processor, Nature 601, 531 (2022)"
# paper_url = "https://doi.org/10.1038/s41586-021-04257-w"
# ///
"""A crystal breaks the symmetry of space, because its atoms repeat only after a certain distance. A time crystal does the same with time: it is driven
periodically and answers with twice the period. Random couplings keep the drive from heating it up. In 2021 a chain of 20 superconducting qubits showed this
for all kinds of first states. This program runs the same circuit."""

# %% Model
# Every cycle turns all qubits almost by $\pi$ about x and then applies random couplings and fields:
#
#     U = \exp\left( -\frac{i}{2} \sum_i h_i Z_i \right) \exp\left( -\frac{i}{4} \sum_i \phi_i Z_i Z_{i+1} \right) \exp\left( -\frac{i}{2} \pi g \sum_i X_i \right)
#
# The angles are drawn once from $\phi_i \in [-1.5\pi, -0.5\pi]$ and $h_i \in [-\pi, \pi]$ and stay the same in all cycles. With $g = 1$ every cycle
# flips all spins, and the sign of the magnetization alternates. The question is whether this survives if $g$ is a little smaller.

# %% Observable
# The measured value compares every qubit with its first value $s_i = \pm 1$ and averages over the chain:
#
#     A(t) = \frac{1}{20} \sum_i s_i \, \langle Z_i(t) \rangle

# %% Program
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

# %% Check
# The exact column is a separate NumPy program. It writes the state of the 20 qubits as a matrix with 1024 rows and turns ten qubits at once, so it shares the circuit and the random
# angles with PathTube, and no code. The two agree in all digits, because PathTube also follows the complete state here and its estimated error is 0.
#
# At $g = 0.97$ the sign still alternates after 40 cycles, and at $g = 0.60$ the memory is lost after a few. The paper finds the transition between the two kinds of
# behaviour between $g = 0.83$ and $0.88$.

# %% Change: Another first state
# In a time crystal every first state shows the alternation, and not only a few special ones. This one is among the states of the experiment.
# - first_state = [qubit % 2 for qubit in range(QUBITS)]
# + first_state = [int(value) for value in "00111000010011001111"]

# %% Change: Equal couplings
# This is the second case of the experiment, in which all $\phi_i$ are equal to $-0.4$ and the fields remain random. The irregular first state loses most of its magnetization, and
# 0.37 is left after 40 cycles. With random couplings the same state keeps 0.96. The regular first state of the program hides the difference, because it would keep 0.92 with
# equal couplings as well, and for this reason the experiment compares many first states.
# - first_state = [qubit % 2 for qubit in range(QUBITS)]
# + first_state = [int(value) for value in "00111000010011001111"]
# - couplings = generator.uniform(-1.5 * np.pi, -0.5 * np.pi, QUBITS - 1)
# + couplings = np.full(QUBITS - 1, -0.4)

# %% Test
for strength in (0.9, 0.97):
    assert abs(after(7, strength).value - exact(7, strength)) < 1e-9
for cycles in (3, 4):
    assert abs(after(cycles, 1.0).value - (-1) ** cycles) < 1e-9
