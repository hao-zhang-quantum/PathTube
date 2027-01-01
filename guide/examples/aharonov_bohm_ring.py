# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Aharonov-Bohm ring"
# level = "basics"
# summary = "A magnetic flux through a ring decides whether the two halves of an electron wave meet in phase, although the electron never touches the field."
# find = "a magnetic flux or a vector potential on a lattice, or the interference of two paths"
# system = "one particle on a lattice"
# lattice = "ring"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "40 sites"
# caption = '(a) Probability of finding the electron on each site of the ring, for the flux $\Phi$ in units of the flux quantum $\Phi_0$. The electron starts at site 0, and site 20 is opposite. The colours follow the square root of the probability. (b) Probability of finding it opposite the start at time 11.'
# ///
"""An electron starts on one side of a ring and reaches the other side along two paths at once. A magnetic field passes through the hole of the ring, where the
electron never is. The flux of this field still changes the phase between the two paths, and with it the probability of arriving."""

# %% Model
# The electron hops between neighbouring sites of a ring. A flux $\Phi$ through the ring gives a hop around the ring the phase $\varphi = 2\pi \Phi/\Phi_0$, with
# the flux quantum $\Phi_0 = h/e$. It does not matter how the phase is distributed, and here it sits on a single bond, from the last site to the first:
#
#     H = -J \sum_n \left( e^{i \varphi_n} c^\dagger_{n+1} c_n + \mathrm{h.c.} \right), \qquad \sum_n \varphi_n = \varphi
#
# Every site becomes one qubit, $|1\rangle$ with the electron and $|0\rangle$ without. A hop with the phase $\varphi_n$ is
# $(XX + YY)/2$ times $\cos \varphi_n$ plus $(XY - YX)/2$ times $\sin \varphi_n$.

# %% Observable
# The electron starts on one side of the ring. The measured value is the probability of finding it on the opposite site $s$ at the time $t$:
#
#     P_s(t) = \langle c^\dagger_s c_s \rangle = \frac{1 - \langle Z_s \rangle}{2}

# %% Program
import numpy as np
import pathtube as pt

SITES, TIME = 40, 11.0
OPPOSITE = SITES // 2

bonds = [(site, (site + 1) % SITES) for site in range(SITES)]
qubits = pt.Qubits(pt.Lattice(bonds))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
one_electron = qubits.computational_basis_state([1] + [0] * (SITES - 1))


def hamiltonian(flux):
    """With hopping 1, and with the flux in units of the flux quantum."""
    phases = np.zeros(SITES)
    phases[-1] = 2 * np.pi * flux
    return -sum(np.cos(phase) / 2 * (x[i] * x[j] + y[i] * y[j])
                + np.sin(phase) / 2 * (x[i] * y[j] - y[i] * x[j])
                for phase, (i, j) in zip(phases, bonds))


def probability(flux, site=OPPOSITE, time=TIME):
    evolution = pt.time_evolution(hamiltonian(flux), time)
    occupation = (1 - z[site]) / 2
    return pt.expectation(occupation, one_electron, evolution).compute(target_error=1e-4)


def exact(flux, site=OPPOSITE, time=TIME):
    """The sum over all numbers of turns around the ring, each with its Bessel function."""
    angles = 2 * np.pi * np.arange(400) / 400
    amplitude = 0
    for turns in (-2, -1, 0, 1):
        hops = site + turns * SITES
        bessel = np.mean(np.cos(hops * angles - 2 * time * np.sin(angles)))
        amplitude += 1j ** hops * bessel * np.exp(2j * np.pi * flux * turns)
    return abs(amplitude) ** 2


if __name__ == "__main__":
    print("flux    PathTube   estimated error   exact")
    for flux in (0.0, 0.25, 0.5, 0.75, 1.0):
        result = probability(flux)
        print(f"{flux:.2f}    {result.value:.5f}    {result.estimated_error:.0e}             {exact(flux):.5f}")

# %% Check
# The formula adds the amplitudes of all paths from the start to the site. A path that ends $m$ hops further in one direction has the amplitude $i^m J_m(2Jt)$ with the Bessel
# function $J_m$, and every full turn around the ring adds the phase $\varphi$. At time 11 only the two direct paths matter, and their sum is
#
#     P = 4 J_{20}^2(2Jt) \cos^2 \frac{\varphi}{2}
#
# The probability vanishes at half a flux quantum and returns at a full one. The formula shares the Hamiltonian with the program, but no qubits and no time steps.

# %% Change: Phase spread over all bonds
# A vector potential that is the same everywhere on the ring describes the same flux. The Hamiltonian is different, and all probabilities are the same.
# -     phases = np.zeros(SITES)
# -     phases[-1] = 2 * np.pi * flux
# +     phases = np.full(SITES, 2 * np.pi * flux / SITES)

# %% Change: One path blocked
# When one bond of the left half is cut, the electron arrives along a single path. There is nothing to interfere with, and the flux has no effect.
# -     phases = np.zeros(SITES)
# +     phases, intact = np.zeros(SITES), np.arange(SITES) != 30
# -     return -sum(np.cos(phase) / 2 * (x[i] * x[j] + y[i] * y[j])
# -                 + np.sin(phase) / 2 * (x[i] * y[j] - y[i] * x[j])
# -                 for phase, (i, j) in zip(phases, bonds))
# +     return -sum(np.cos(phase) / 2 * (x[i] * x[j] + y[i] * y[j])
# +                 + np.sin(phase) / 2 * (x[i] * y[j] - y[i] * x[j])
# +                 for phase, (i, j), whole in zip(phases, bonds, intact) if whole)
# -     for turns in (-2, -1, 0, 1):
# +     for turns in (0,):

# %% Test
for flux in (0.0, 0.3, 0.5):
    for site, time in ((OPPOSITE, 11.0), (OPPOSITE - 3, 14.0), (0, 5.0)):
        result = probability(flux, site, time)
        assert result.converged and abs(result.value - exact(flux, site, time)) <= result.estimated_error + 1e-9
