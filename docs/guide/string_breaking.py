# /// script
# dependencies = ["pathtube"]
# ///
"""Quarks cannot be separated: the energy of the string between them grows with the distance, until it breaks and new quarks appear at the ends. A chain of
trapped ions showed this process in real time for a much simpler theory with one dimension of space. This program follows the charges along the string for the
couplings of the experiment."""
import numpy as np
import pathtube as pt

IONS, MOTION, TENSION = 13, 1.0, 0.6                    # g and h in units of J
TIMES = (0.5, 1.0, 2.0, 4.0)

strength = np.exp(-0.78 * (np.arange(200) - 1))         # J_r for the distance r, up to very far ions
strength[0] = 0


def field_of_one_side(distance):
    """From the ions that do not move: the nearest one is down, all others are up."""
    return strength[distance + 1:].sum() - strength[distance]


fields = np.array([TENSION + field_of_one_side(ion + 1) + field_of_one_side(IONS - ion)
                   for ion in range(IONS)])
first_state = [1] * IONS

qubits = pt.Qubits(IONS)
x, z = qubits.pauli_x, qubits.pauli_z
hamiltonian = (-sum(strength[j - i] * z[i] * z[j] for j in range(IONS) for i in range(j))
               - sum(field * spin for field, spin in zip(fields, z)) - MOTION * sum(x))


def charge(bond, time):
    """The density between the ions `bond - 1` and `bond`."""
    evolution = pt.time_evolution(hamiltonian, time)
    start = qubits.computational_basis_state(first_state)
    charge = (1 - z[bond - 1] * z[bond]) / 2
    return pt.expectation(charge, start, evolution).compute(target_error=0.002)


def exact(bonds, time, steps_per_time=10):
    """The same from the power series of the evolution, for all 8192 states."""
    states = np.arange(2 ** IONS)
    spins = np.array([1 - 2 * (states >> ion & 1) for ion in range(IONS)])
    energy = -fields @ spins
    for i in range(IONS):
        for j in range(i):
            energy = energy - strength[i - j] * spins[i] * spins[j]
    state = np.zeros(len(states), complex)
    state[sum(value << ion for ion, value in enumerate(first_state))] = 1
    steps = round(steps_per_time * time)
    for _ in range(steps):
        term = state
        for order in range(1, 40):
            flipped = sum(term[states ^ (1 << ion)] for ion in range(IONS))
            term = -1j * time / steps / order * (energy * term - MOTION * flipped)
            state = state + term
    weights = np.abs(state) ** 2
    return [weights @ (1 - spins[bond - 1] * spins[bond]) / 2 for bond in bonds]


if __name__ == "__main__":
    print("time    bond 1    exact     bond 3    exact     bond 6    exact")
    for time in TIMES:
        row = [value for bond, reference in zip((1, 3, 6), exact((1, 3, 6), time))
               for value in (charge(bond, time).value, reference)]
        print(f"{time:.1f}/J   " + "    ".join(f"{value:.4f}" for value in row))
