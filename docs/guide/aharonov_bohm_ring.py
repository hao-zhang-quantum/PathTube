# /// script
# dependencies = ["pathtube"]
# ///
"""An electron starts on one side of a ring and reaches the other side along two paths at once. A magnetic field passes through the hole of the ring, where the
electron never is. The flux of this field still changes the phase between the two paths, and with it the probability of arriving."""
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
