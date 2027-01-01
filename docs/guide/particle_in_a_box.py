# /// script
# dependencies = ["pathtube"]
# ///
"""A wave packet at rest in the left part of a box spreads and is reflected by the walls until the density looks irregular. After a time that depends
only on the mass and the width of the box it is back in its original form, and after half of that time it is its own mirror image on the right."""
import numpy as np
import pathtube as pt

SITES, STEPS = 19, 800
SPACING = 1 / (SITES + 1)
REVIVAL = 4 / np.pi

position = SPACING * np.arange(1, SITES + 1)
wave = np.exp(-(position - 0.3) ** 2 / (4 * 0.1 ** 2))

qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))


def kinetic(i, j):
    """The element of p^2/2 between two points, with the mirror images behind both walls."""
    weights = {0: 49 / 18, 1: -3 / 2, 2: 3 / 20, 3: -1 / 90}
    direct, left, right = abs(i - j), i + j + 2, 2 * SITES - i - j
    return (weights.get(direct, 0) - weights.get(left, 0) - weights.get(right, 0)) / (2 * SPACING ** 2)


hamiltonian = sum(kinetic(i, i) * occupation[i] for i in range(SITES)) + sum(
    kinetic(i, j) / 2 * (x[i] * x[j] + y[i] * y[j])
    for i in range(SITES) for j in range(i + 1, min(i + 4, SITES)))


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


def average_position():
    """After every time step, from a single calculation."""
    evolution = prepare(wave).then(
        pt.time_evolution(hamiltonian, REVIVAL, time_step=REVIVAL / STEPS, order=4))
    observable = sum(position[site] * occupation[site] for site in range(SITES))
    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
    return series.values[-STEPS - 1:]                          # without the gates of `prepare`


def exact(time):
    """From the sine waves and their energies."""
    number = np.arange(1, SITES + 1)
    sines = np.sin(np.pi * np.outer(position, number))
    phases = np.exp(-1j * np.pi ** 2 * number ** 2 / 2 * time)
    density = abs(sines @ (phases * (sines.T @ wave))) ** 2
    return position @ density / density.sum()


if __name__ == "__main__":
    values = average_position()
    print("time     average position   exact")
    for fraction in (0.0, 0.1, 0.25, 0.5, 1.0):
        value = values[round(fraction * STEPS)]
        print(f"{fraction:.2f} T   {value:.3f}              {exact(fraction * REVIVAL):.3f}")
