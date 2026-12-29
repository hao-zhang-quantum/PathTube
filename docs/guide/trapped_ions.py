# /// script
# dependencies = ["pathtube"]
# ///
"""If only neighbours interact, a signal travels through a quantum system with a limited speed, much like light. Ions in a trap interact over
long distances, and in 2014 two experiments followed how correlations spread there. This program computes the correlations in a chain of 11 ions with the
four power laws of one of these experiments."""
import numpy as np
import pathtube as pt

IONS, COUPLING = 11, 1.0
EXPONENTS = (0.63, 0.83, 1.00, 1.19)                    # the values of the experiment

qubits = pt.Qubits(IONS)
x, z = qubits.pauli_x, qubits.pauli_z
start = qubits.computational_basis_state([1] * IONS)


def strength(i, j, exponent):
    return COUPLING / abs(i - j) ** exponent if i != j else 0.0


def hamiltonian(exponent):
    return sum(strength(i, j, exponent) * x[i] * x[j] for j in range(IONS) for i in range(j))


def correlation(i, j, exponent, time):
    evolution = pt.time_evolution(hamiltonian(exponent), time)
    values = [pt.expectation(observable, start, evolution).compute().value
              for observable in (z[i] * z[j], z[i], z[j])]
    return values[0] - values[1] * values[2]


def exact(i, j, exponent, time):
    others = [k for k in range(IONS) if k not in (i, j)]
    first = np.array([strength(i, k, exponent) for k in others])
    second = np.array([strength(j, k, exponent) for k in others])
    together = (np.prod(np.cos(2 * (first + second) * time))
                + np.prod(np.cos(2 * (first - second) * time))) / 2
    alone = np.prod(np.cos(2 * first * time)) * np.prod(np.cos(2 * second * time))
    return together - alone * np.cos(2 * strength(i, j, exponent) * time) ** 2


if __name__ == "__main__":
    print("exponent   ions     J t = 0.1   exact       J t = 0.3   exact")
    for exponent in EXPONENTS:
        for other in (1, 5, 10):
            row = [function(0, other, exponent, time) for time in (0.1, 0.3)
                   for function in (correlation, exact)]
            print(f"{exponent:.2f}       1, {other + 1:<2}"
                  + "".join(f"   {value:+.6f}" for value in row))
