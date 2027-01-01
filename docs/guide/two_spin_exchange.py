# /// script
# dependencies = ["pathtube"]
# ///
"""One spin points up and its neighbour points down. The exchange interaction between them swaps the two directions, and swaps them back after twice the
time. The frequency is the energy difference between the singlet and the triplet state of the pair."""
import numpy as np
import pathtube as pt

EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0

qubits = pt.Qubits(2)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
product = (x[0] * x[1] + y[0] * y[1] + z[0] * z[1]) / 4                  # S_1 . S_2
hamiltonian = EXCHANGE * product + FIELD_DIFFERENCE / 4 * (z[0] - z[1])

up_down = qubits.computational_basis_state([0, 1])
observables = [z[0] / 2, z[1] / 2, 3 / 2 + 2 * product]                  # S_1z, S_2z, total spin


def measured(time):
    evolution = pt.time_evolution(hamiltonian, time)
    return [pt.expectation(observable, up_down, evolution).compute(target_error=1e-4).value
            for observable in observables]


def exact(time):
    """The z component of the first spin."""
    frequency = np.hypot(EXCHANGE, FIELD_DIFFERENCE)
    return 0.5 - (EXCHANGE / frequency * np.sin(frequency * time / 2)) ** 2


if __name__ == "__main__":
    print("J t/pi   first spin   exact     second spin   total spin squared")
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0, 2.0):
        time = fraction * np.pi / EXCHANGE
        first, second, squared = np.round(measured(time), 6) + 0.0
        print(f"{fraction:.2f}     {first:7.4f}     {exact(time):7.4f}     {second:7.4f}       {squared:.4f}")
