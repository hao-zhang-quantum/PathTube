# /// script
# dependencies = ["pathtube"]
# ///
"""A crystal breaks the symmetry of space, because its atoms repeat only after a certain distance. A time crystal does the same with time: it is driven
periodically and answers with twice the period. Random couplings keep the drive from heating it up. In 2021 a chain of 20 superconducting qubits showed this
for all kinds of first states. This program runs the same circuit."""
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
