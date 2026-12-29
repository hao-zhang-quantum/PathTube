# /// script
# dependencies = ["pathtube"]
# ///
"""In a quench, a system in a simple state suddenly gets a new Hamiltonian. This program starts with a chain of spins that all point up and switches on a
transverse field. Pairs of domain walls appear and move apart, and the magnetization decays, even though the dynamics is reversible and has no friction."""
import numpy as np
import pathtube as pt

SPINS, COUPLING = 40, 1.0
MIDDLE = SPINS // 2

qubits = pt.Qubits(pt.Chain(SPINS))
x, z = qubits.pauli_x, qubits.pauli_z


def hamiltonian(field):
    return -COUPLING * sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - field * sum(x)


def magnetization(field, time):
    evolution = pt.time_evolution(hamiltonian(field), time)
    return pt.expectation(z[MIDDLE], qubits.all_zeros(), evolution).compute(target_error=0.003)


def exact(field, time):
    """The absolute value of <Z> from free fermions, with two Majorana operators for each spin."""
    size = 2 * (SPINS + 1)                              # one more spin, which never moves
    rates, start = np.zeros((size, size)), np.zeros((size, size))
    for spin in range(1, SPINS + 1):
        rates[2 * spin, 2 * spin + 1] = 2 * field
    for spin in range(1, SPINS):
        rates[2 * spin + 1, 2 * spin + 2] = -2 * COUPLING
    for spin in range(SPINS):
        start[2 * spin + 1, 2 * spin + 2] = 1
    levels, waves = np.linalg.eigh(1j * (rates - rates.T))
    rotation = (waves @ (np.exp(-1j * levels * time)[:, None] * waves.conj().T)).real
    pairs = rotation @ (start - start.T) @ rotation.T
    string = slice(1, 2 * MIDDLE + 3)                   # from the additional spin to the middle
    return np.sqrt(abs(np.linalg.det(pairs[string, string])))


if __name__ == "__main__":
    print("field     time    <Z>       estimated error   exact")
    for field in (0.5, 1.0):
        for time in (1.0, 2.0, 4.0):
            result = magnetization(field, time)
            print(f"{field:.1f} J   {time:3.0f}/J    {result.value:.4f}    "
                  f"{result.estimated_error:.4f}            {exact(field, time):.4f}")
