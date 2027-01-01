# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Free wave packet"
# level = "basics"
# summary = "A wave packet moves like a classical particle and spreads. The positions that contribute to a click of a detector surround the straight line that leads to it."
# find = "a wave function on a grid, or any initial state of one particle that is not a product state"
# system = "one particle on a line"
# lattice = "chain"
# evolution = "constant Hamiltonian"
# observable = "sum over sites"
# reference = "exact formula"
# size = "61 grid points"
# caption = '(a) Probability density of the packet. (b) The path tube of a detector that looks for the particle at the position $x$ at time 5: how much every position at an earlier time contributes to the probability of finding it there. Negative shares come from interference. The line is the path of a classical particle from the center of the packet to the detector.'
# ///
"""A free particle starts as a Gaussian wave packet. Its center moves with constant velocity, and its width grows because the packet contains a range of
momenta. This program puts the wave function on a grid and compares the average position and the width with the exact formulas."""

# %% Model
# With $\hbar = m = 1$ the Hamiltonian is $H = p^2/2$. The packet starts at the average position $x_0$, with the average momentum $k$ and the width $\sigma$:
#
#     \psi(x) \propto \exp\left( -\frac{(x - x_0)^2}{4 \sigma^2} + i k x \right)
#
# Every point of the grid becomes one qubit, $|1\rangle$ with the particle and $|0\rangle$ without. The second derivative in $p^2$ is computed from three
# neighbours on each side, and every neighbour becomes a hop $(XX + YY)/2$. There is always one particle, so PathTube follows 61 configurations and not $2^{61}$.
#
# A calculation starts from a product state. The particle therefore starts on the first point, and a chain of gates distributes it: each gate leaves
# the right part of the wave function on its point and passes the rest on.

# %% Observable
# The average position and the width $\sigma$ are sums over the occupations of the grid points $x_i$:
#
#     \langle x \rangle = \sum_i x_i \, \langle n_i \rangle, \qquad \sigma^2 = \sum_i (x_i - \langle x \rangle)^2 \, \langle n_i \rangle, \qquad n_i = \frac{1 - Z_i}{2}

# %% Program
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

# %% Check
# The exact columns are the textbook result for a free particle on a continuous line:
#
#     \langle x \rangle = x_0 + k t, \qquad \Delta x = \sigma \sqrt{1 + \left( \frac{t}{2 \sigma^2} \right)^2}
#
# It knows nothing of the grid, so the comparison tests the grid as well as the evolution. All values agree to 0.01. A grid is fine enough when its
# spacing is small compared with the wavelengths in the packet, and large enough when the packet does not reach its ends.

# %% Change: Wider packet
# A packet that is twice as wide contains half the range of momenta, and it has hardly spread at time 5.
# - START, MOMENTUM, WIDTH = -4.0, 1.2, 1.0
# + START, MOMENTUM, WIDTH = -4.0, 1.2, 2.0

# %% Change: Constant force
# A potential is a sum over the occupations. Under a constant force the center moves with constant acceleration, and the width grows as it does without a force.
# - def prepare(wave):
# + FORCE = 0.2
# + kinetic = kinetic - FORCE * sum(position[i] * occupation[i] for i in range(SITES))
# +
# +
# + def prepare(wave):
# -     return START + MOMENTUM * time, WIDTH * np.sqrt(1 + (time / (2 * WIDTH ** 2)) ** 2)
# +     return (START + MOMENTUM * time + FORCE * time ** 2 / 2,
# +             WIDTH * np.sqrt(1 + (time / (2 * WIDTH ** 2)) ** 2))

# %% Change: Path tube of a detector
# The path tube of an expectation value holds the configurations that contribute to it at every moment. For one particle these are positions. They
# surround the straight line from the center of the packet to the detector, and the region becomes narrow as it approaches the detector.
# - if __name__ == "__main__":
# + def positions_that_contribute(site, duration, times):
# +     """To the probability of finding the particle on this site, at earlier times."""
# +     evolution = packet.then(pt.time_evolution(kinetic, duration, time_step=0.05))
# +     detector = pt.expectation(occupation[site], first_site, evolution)
# +     result = detector.compute(method="path_tube", max_configurations=64, qubits_per_group=1)
# +     contributions = []
# +     for time in times:
# +         tube = result.path_tube(packet.duration + time)
# +         # The constant 1/2 in (1 - Z)/2 is not part of the tube. The last term adds it.
# +         shares = tube.contributions + abs(tube.forward_amplitudes) ** 2 / 2
# +         sites = np.argmax(tube.configurations, axis=1)
# +         contributions.append(np.bincount(sites, shares, SITES))
# +     return result.value, contributions
# +
# +
# + if __name__ == "__main__":
# +     times = (1.0, 3.0, 4.0, 4.8)
# +     probability, contributions = positions_that_contribute(41, 5.0, times)
# +     print(f"detector at {position[41]:.1f}, probability {probability:.3f}")
# +     for time, shares in zip(times, contributions):
# +         inside = position[abs(shares) > 0.02 * probability]
# +         line = START + (position[41] - START) * time / 5
# +         print(f"time {time}   {inside.min():5.1f} to {inside.max():4.1f}   straight line {line:5.1f}")
# +     print()

# %% Test
def on_the_grid(values, time):
    """With the matrix of the Hamiltonian for one particle, which shares the grid with the program."""
    hops = sum(weight / (2 * SPACING ** 2) * (np.eye(SITES, k=distance) + np.eye(SITES, k=-distance)) for distance, weight in ((1, -3 / 2), (2, 3 / 20), (3, -1 / 90)))
    wave = np.exp(-(position - START) ** 2 / (4 * WIDTH ** 2) + 1j * MOMENTUM * position)
    levels, waves = np.linalg.eigh(hops)
    return values @ abs(waves @ (np.exp(-1j * levels * time) * (waves.T @ wave))) ** 2 / np.sum(abs(wave) ** 2)


for time in (0.0, 1.7, 5.0):
    assert abs(average(position, time) - on_the_grid(position, time)) < 0.02
    assert abs(average(position ** 2, time) - on_the_grid(position ** 2, time)) < 0.02
    assert np.allclose(center_and_width(time), exact(time), atol=0.02)
