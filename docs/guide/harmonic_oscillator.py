# /// script
# dependencies = ["pathtube"]
# ///
"""The ground state of a harmonic oscillator is pushed aside and released. It swings back and forth like a classical particle and keeps its shape, which
makes it a coherent state. This program follows the average position and the width of the packet."""
import numpy as np
import pathtube as pt

SITES, SPACING = 45, 0.25
START, WIDTH = -2.0, np.sqrt(1 / 2)
PERIOD, STEPS = 2 * np.pi, 200

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))
potential = sum(position[i] ** 2 / 2 * occupation[i] for i in range(SITES))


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


packet = prepare(np.exp(-(position - START) ** 2 / (4 * WIDTH ** 2)))


def average(values):
    """The average of a function of the position after every time step."""
    observable = sum(values[site] * occupation[site] for site in range(SITES))
    evolution = packet.then(
        pt.time_evolution(kinetic + potential, PERIOD, time_step=PERIOD / STEPS, order=4))
    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
    return series.values[-STEPS - 1:]                          # without the gates of `prepare`


def center_and_width():
    center = average(position)
    return center, np.sqrt(average(position ** 2) - center ** 2)


def exact(time):
    spreading = np.sin(time) / (2 * WIDTH)
    return START * np.cos(time), np.sqrt((WIDTH * np.cos(time)) ** 2 + spreading ** 2)


if __name__ == "__main__":
    centers, widths = center_and_width()
    print("time     center   exact    width   exact")
    for fraction in (0.0, 0.125, 0.25, 0.5, 1.0):
        step, (center, width) = round(fraction * STEPS), exact(fraction * PERIOD)
        print(f"{fraction:.3f} T  {centers[step]:6.2f}  {center:6.2f}    "
              f"{widths[step]:5.2f}   {width:5.2f}")
