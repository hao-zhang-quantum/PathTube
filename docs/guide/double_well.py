# /// script
# dependencies = ["pathtube"]
# ///
"""In the ammonia molecule the nitrogen atom can be on either side of the plane of the three hydrogen atoms, and it moves from one side to the other
through a barrier. A particle in a double well shows the same motion. This program starts it on the left and computes when it is on the right."""
import numpy as np
import pathtube as pt

SITES, SPACING, STEPS = 33, 0.3, 1000
BARRIER, DISTANCE = 2.0, 1.5

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))
energies = BARRIER * (position ** 2 / DISTANCE ** 2 - 1) ** 2
potential = sum(energies[i] * occupation[i] for i in range(SITES))
wave = np.exp(-(position + DISTANCE) ** 2 / (4 * 0.5 ** 2))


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


def left(duration):
    """The probability of finding the particle in the left well, after every time step."""
    half = [0.5 if site == SITES // 2 else float(site < SITES // 2) for site in range(SITES)]
    observable = sum(half[site] * occupation[site] for site in range(SITES))
    evolution = prepare(wave).then(
        pt.time_evolution(kinetic + potential, duration, time_step=duration / STEPS, order=4))
    series = pt.expectation(observable, first_site, evolution).time_series(target_error=0.01)
    return series.values[-STEPS - 1:]                          # without the gates of `prepare`


hops = {1: -3 / 4, 2: 3 / 40, 3: -1 / 180}                # the same Hamiltonian as a matrix
matrix = np.diag(energies + 49 / 36 / SPACING ** 2) + sum(
    hop / SPACING ** 2 * (np.eye(SITES, k=distance) + np.eye(SITES, k=-distance))
    for distance, hop in hops.items())
levels, waves = np.linalg.eigh(matrix)
splitting = levels[1] - levels[0]


def exact(time):
    """From all eigenvectors of the matrix."""
    final = waves @ (np.exp(-1j * levels * time) * (waves.T @ wave))
    density = abs(final) ** 2 / np.sum(wave ** 2)
    return density[:SITES // 2].sum() + density[SITES // 2] / 2


if __name__ == "__main__":
    period = 2 * np.pi / splitting
    values = left(period)
    print(f"splitting {splitting:.3f}, period T = {period:.1f}")
    print("time     left     exact    two states")
    for fraction in (0.0, 0.125, 0.25, 0.5, 1.0):
        time, value = fraction * period, values[round(fraction * STEPS)]
        print(f"{fraction:.3f} T  {value:.3f}    {exact(time):.3f}    "
              f"{np.cos(splitting * time / 2) ** 2:.3f}")
