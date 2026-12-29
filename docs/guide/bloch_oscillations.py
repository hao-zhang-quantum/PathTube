# /// script
# dependencies = ["pathtube"]
# ///
"""A constant force does not carry an electron through a perfect crystal. The electron spreads over a few sites, turns around, and is back where it
started after one period. This program computes the probability of finding it on each site, for one electron on a chain of 41 sites."""
import numpy as np
import pathtube as pt

SITES, HOPPING, FORCE = 41, 1.0, 1.0
START = SITES // 2
PERIOD = 2 * np.pi / FORCE

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
occupation = [(1 - z[site]) / 2 for site in range(SITES)]

hopping = -HOPPING / 2 * sum(x[i] * x[j] + y[i] * y[j] for i, j in qubits.lattice.bonds)
force = FORCE * sum((site - START) * occupation[site] for site in range(SITES))
one_electron = qubits.computational_basis_state(
    [int(site == START) for site in range(SITES)])


def probability(site, time):
    """Of finding the electron on this site."""
    evolution = pt.time_evolution(hopping + force, time)
    return pt.expectation(occupation[site], one_electron, evolution).compute(target_error=1e-4)


def exact(site, time):
    """The square of the Bessel function J_n(4 J/F sin(F t / 2)), n sites from the start."""
    angles = 2 * np.pi * np.arange(200) / 200
    argument = 4 * HOPPING / FORCE * np.sin(FORCE * time / 2)
    return np.mean(np.cos((site - START) * angles - argument * np.sin(angles))) ** 2


if __name__ == "__main__":
    print("time   site    PathTube   estimated error   exact")
    for fraction in (0.25, 0.5, 1.0):
        for distance in (0, 2, 4):
            site, time = START + distance, fraction * PERIOD
            result = probability(site, time)
            print(f"{fraction:.2f} T  {distance:+d}   {result.value:9.6f}   "
                  f"{result.estimated_error:.0e}            {exact(site, time):9.6f}")
