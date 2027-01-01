# /// script
# dependencies = ["pathtube"]
# ///
"""A free particle starts as a Gaussian wave packet. Its center moves with constant velocity, and its width grows because the packet contains a range of
momenta. This program puts the wave function on a grid and compares the average position and the width with the exact formulas."""
import numpy as np
import pathtube as pt

SITES, SPACING = 61, 0.4
START, MOMENTUM, WIDTH = -4.0, 1.2, 1.0

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))


def prepare(wave):
    """The circuit that turns a particle on the first site into this wave function."""
    rest = np.sqrt(np.cumsum(abs(wave[::-1]) ** 2)[::-1])              # from a site to the end
    gates = []
    for site in range(SITES - 1):
        stay, move = wave[site] / rest[site], rest[site + 1] / rest[site]
        gates.append(pt.gates.unitary([[1, 0, 0, 0], [0, np.conj(stay), move, 0],
                                       [0, -move, stay, 0], [0, 0, 0, 1]], site, site + 1))
    last_phase = np.diag([1, wave[-1] / rest[-1]])
    return pt.Circuit(gates + [pt.gates.unitary(last_phase, SITES - 1)])


packet = prepare(np.exp(-(position - START) ** 2 / (4 * WIDTH ** 2) + 1j * MOMENTUM * position))


def average(values, time):
    """The average of a function of the position, given by its values on the grid."""
    observable = sum(values[site] * occupation[site] for site in range(SITES))
    evolution = packet.then(pt.time_evolution(kinetic, time))
    return pt.expectation(observable, first_site, evolution).compute(target_error=0.02).value


def center_and_width(time):
    center = average(position, time)
    return center, np.sqrt(average((position - center) ** 2, time))


def exact(time):
    return START + MOMENTUM * time, WIDTH * np.sqrt(1 + (time / (2 * WIDTH ** 2)) ** 2)


if __name__ == "__main__":
    print("time    center   exact    width   exact")
    for time in (0.0, 1.0, 3.0, 5.0):
        (center, width), (exact_center, exact_width) = center_and_width(time), exact(time)
        print(f"{time:.1f}     {center:6.2f}  {exact_center:6.2f}    {width:5.2f}   {exact_width:5.2f}")
