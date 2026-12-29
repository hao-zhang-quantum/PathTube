# /// script
# dependencies = ["pathtube"]
# ///
"""Real devices never have exactly the parameters that one asks for. How much a small error matters is the derivative of the measured value with respect to the parameter, and
there is one for every field and every bond. In a system with local interactions a distant parameter has no influence until a signal from there has arrived. This
program computes the derivatives of one value with respect to the fields on many spins."""
import numpy as np
import pathtube as pt

SPINS, COUPLING, FIELD, FARTHEST = 24, 1.0, 0.7, 5
MIDDLE = SPINS // 2

qubits = pt.Qubits(pt.Chain(SPINS))
x, z = qubits.pauli_x, qubits.pauli_z
hamiltonian = -COUPLING * sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - FIELD * sum(x)


def responses(time):
    """The derivatives of <X> in the middle with respect to the fields at growing distance."""
    evolution = pt.time_evolution(hamiltonian, time, time_step=0.02)
    problem = pt.expectation(x[MIDDLE], qubits.all_zeros(), evolution)
    result = problem.compute(target_error=1e-3)
    # The field on spin j multiplies the term -X_j
    return [result.derivative(with_respect_to=-x[MIDDLE + distance])
            for distance in range(FARTHEST + 1)]


def magnetization(fields, time):
    """<X> in the middle from free fermions, for any list of fields."""
    size = 2 * SPINS                                    # two Majorana operators for each spin
    rates, start = np.zeros((size, size)), np.zeros((size, size))
    rates[range(0, size, 2), range(1, size, 2)] = -2 * np.array(fields)
    rates[range(1, size - 1, 2), range(2, size, 2)] = 2 * COUPLING
    start[range(1, size - 1, 2), range(2, size, 2)] = 1
    levels, waves = np.linalg.eigh(1j * (rates - rates.T))
    rotation = (waves @ (np.exp(-1j * levels * time)[:, None] * waves.conj().T)).real
    return (rotation @ (start - start.T) @ rotation.T)[2 * MIDDLE + 1, 2 * MIDDLE]


def exact(distance, time, change=1e-4):
    """The difference between two values with slightly different fields."""
    fields = np.full(SPINS, FIELD)
    bump = change * (np.arange(SPINS) == MIDDLE + distance)
    difference = magnetization(fields + bump, time) - magnetization(fields - bump, time)
    return difference / (2 * change)


if __name__ == "__main__":
    for time in (1.0, 3.0):
        print(f"J t = {COUPLING * time:g}")
        print("distance   derivative   estimated error   exact")
        for distance, response in enumerate(responses(time)):
            print(f"{distance}          {response.value:+.5f}     {response.estimated_error:.4f}"
                  f"            {exact(distance, time):+.5f}")
