# /// script
# dependencies = ["pathtube"]
# ///
"""Fermions fill every second site of a chain and are then allowed to hop. Their densities become correlated, and the correlations spread at a finite
speed, even though quantum mechanics has no speed of light built in. This program computes the correlation of two sites at any distance, with or
without a repulsion between neighbours."""
import numpy as np
import pathtube as pt

SITES, HOPPING, REPULSION, TIME, FARTHEST = 40, 1.0, 2.0, 1.0, 7
MIDDLE = SITES // 2

qubits = pt.Qubits(pt.Chain(SITES))
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z


def hamiltonian(repulsion):
    return sum(-HOPPING / 2 * (x[i] * x[j] + y[i] * y[j]) + repulsion / 4 * z[i] * z[j]
               for i, j in qubits.lattice.bonds)


def correlation(distance, time, repulsion):
    """C(d, t) and its estimated error."""
    evolution = pt.time_evolution(hamiltonian(repulsion), time)
    first, second = z[MIDDLE], z[MIDDLE + distance]
    pair, one, two = (
        pt.expectation(observable, qubits.neel_state(), evolution).compute(target_error=0.002)
        for observable in (first * second, first, second))
    value = pair.value - one.value * two.value
    error = (pair.estimated_error + abs(two.value) * one.estimated_error
             + abs(one.value) * two.estimated_error)
    return value / 4, error / 4


def exact(distance, time):
    """Without repulsion, -J_d(4 J t)^2 / 4 with the Bessel function J_d, on an infinite chain."""
    angles = 2 * np.pi * np.arange(200) / 200
    bessel = np.mean(np.cos(distance * angles - 4 * HOPPING * time * np.sin(angles)))
    return -bessel ** 2 / 4


if __name__ == "__main__":
    print(f"J t = {HOPPING * TIME:g}")
    print(f"distance   V = 0                exact       V = {REPULSION / HOPPING:g} J")
    for distance in range(1, FARTHEST + 1):
        free, free_error = correlation(distance, TIME, repulsion=0.0)
        value, error = correlation(distance, TIME, REPULSION)
        print(f"{distance}         {free:+.4f} ± {free_error:.4f}   {exact(distance, TIME):+.4f}   "
              f"{value:+.4f} ± {error:.4f}")
