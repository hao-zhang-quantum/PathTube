# /// script
# dependencies = ["pathtube"]
# ///
"""A particle runs against a barrier that is higher than its energy. In classical mechanics it always turns back. In quantum mechanics a part of the wave
function reaches the other side, and this program computes how large that part is."""
import numpy as np
import pathtube as pt

SITES, SPACING = 61, 0.4
START, MOMENTUM, WIDTH = -6.4, 1.5, 2.0
BARRIER_WIDTH, DURATION = 3 * SPACING, 10.0
ENERGY = MOMENTUM ** 2 / 2

position = SPACING * (np.arange(SITES) - SITES // 2)
qubits = pt.Qubits(SITES)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]
first_site = qubits.computational_basis_state([1] + [0] * (SITES - 1))

kinetic = sum(
    weight / (4 * SPACING ** 2) * (x[i] * x[i + distance] + y[i] * y[i + distance])
    for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)) for i in range(SITES - distance))
in_barrier = sum(occupation[i] for i in range(SITES) if abs(position[i]) < BARRIER_WIDTH / 2)
behind = sum(occupation[i] for i in range(SITES) if position[i] > BARRIER_WIDTH / 2)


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


def transmitted(height):
    """The probability of finding the particle behind the barrier at the end."""
    evolution = packet.then(pt.time_evolution(kinetic + height * in_barrier, DURATION))
    return pt.expectation(behind, first_site, evolution).compute(target_error=0.002).value


def exact(height):
    """The transmission through a rectangular barrier, averaged over the momenta of the packet."""
    momentum = np.linspace(MOMENTUM - 1.4, MOMENTUM + 1.4, 2001)
    share = np.exp(-2 * WIDTH ** 2 * (momentum - MOMENTUM) ** 2)
    inside = np.sqrt(momentum ** 2 - 2 * height + 1e-9j)
    reflection = (height * np.sin(inside * BARRIER_WIDTH) / (momentum * inside)) ** 2
    return np.sum(share / (1 + reflection.real)) / np.sum(share)


if __name__ == "__main__":
    print("V/E    passes    exact")
    for ratio in (0.5, 1.0, 1.5, 2.0, 3.0):
        print(f"{ratio:4.1f}   {transmitted(ratio * ENERGY):.3f}     {exact(ratio * ENERGY):.3f}")
