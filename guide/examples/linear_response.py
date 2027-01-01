# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Response to a local field"
# level = "advanced"
# summary = "How much a spin changes if the field on another spin changes, for all other spins from one calculation."
# find = "the derivative of a result with respect to parameters of the Hamiltonian"
# system = "interacting spins"
# lattice = "chain"
# evolution = "constant Hamiltonian"
# observable = "derivative"
# reference = "free fermions"
# size = "24 spins"
# caption = '(a) Derivative of $\langle X \rangle$ in the middle with respect to the field on a spin at the distance $d$. The colours follow the square root. (b) The derivative at $Jt = 3$.'
# ///
"""Real devices never have exactly the parameters that one asks for. How much a small error matters is the derivative of the measured value with respect to the parameter, and
there is one for every field and every bond. In a system with local interactions a distant parameter has no influence until a signal from there has arrived. This
program computes the derivatives of one value with respect to the fields on many spins."""

# %% Model
# The system is an Ising chain in a transverse field that may be different on every spin:
#
#     H = -J \sum_i Z_i Z_{i+1} - \sum_i h_i X_i
#
# All spins start up.

# %% Observable
# The measured value is $\langle X_m \rangle$ of the spin $m$ in the middle at the time $t$. Its derivative with respect to the field $h_j$ is the
# linear response to a weak field that acts on the spin $j$ from the beginning:
#
#     \frac{\partial \langle X_m(t) \rangle}{\partial h_j} = i \int_0^t ds \, \langle [X_m(t), X_j(s)] \rangle
#
# PathTube computes the derivatives backwards from the observable, so that one calculation serves all parameters.

# %% Program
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

# %% Check
# The transverse magnetization is a product of two free fermion operators, and NumPy computes it from a matrix with 48 rows for any fields. The exact column changes the
# field on one spin by a small amount in both directions and divides the difference, once for every spin. It shares the Hamiltonian with the program, and not the way in which the
# derivative is taken.
#
# At $Jt = 1$ the fields beyond the second neighbour have practically no influence. At $Jt = 3$ the largest response apart from that of the spin itself comes from
# the third neighbour.

# %% Change: Bonds in place of fields
# Any term of the Hamiltonian can be varied. The derivative with respect to the strength of a bond belongs to the operator $-Z_i Z_{i+1}$. The exact column
# is for the fields and does not apply.
# -     # The field on spin j multiplies the term -X_j
# -     return [result.derivative(with_respect_to=-x[MIDDLE + distance])
# -             for distance in range(FARTHEST + 1)]
# +     return [result.derivative(with_respect_to=-z[MIDDLE + distance] * z[MIDDLE + distance + 1])
# +             for distance in range(FARTHEST - 1)]

# %% Change: A square lattice
# Nothing else is needed for a lattice in two dimensions. The distances are along a row, and the many neighbours need a shorter time step. The exact column is
# for the chain and does not apply.
# - SPINS, COUPLING, FIELD, FARTHEST = 24, 1.0, 0.7, 5
# - MIDDLE = SPINS // 2
# + SPINS, COUPLING, FIELD, FARTHEST = 25, 1.0, 0.7, 2
# + MIDDLE = 2 * 5 + 2
# - qubits = pt.Qubits(pt.Chain(SPINS))
# + qubits = pt.Qubits(pt.SquareLattice(5, 5))
# -     evolution = pt.time_evolution(hamiltonian, time, time_step=0.02)
# +     evolution = pt.time_evolution(hamiltonian, time, time_step=0.01)
# -     for time in (1.0, 3.0):
# +     for time in (0.2, 0.4):

# %% Test
for time in (1.5, 2.0):
    for distance, response in enumerate(responses(time)):
        assert abs(response.value - exact(distance, time)) <= max(response.estimated_error, 1e-9)
