# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Neutrino oscillations"
# level = "basics"
# summary = "A neutrino that is made as one flavour is a sum of three masses, and turns into the other flavours and back on its way."
# find = "a system with three or more levels, or a Hamiltonian with complex matrix elements"
# system = "one particle on a lattice"
# lattice = "all pairs"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "3 flavours"
# caption = '(a) Probability of each flavour against the distance $L$ divided by the energy $E$, for the flavour at the start. (b) Probability of finding the flavour of the start, on distances at which the slow oscillation between the two lighter masses becomes visible.'
# ///
"""A muon neutrino leaves an accelerator and arrives as a tau neutrino at a detector several hundred kilometres away. The three flavours are sums of three
states with different masses, whose phases grow at different rates. This program computes the probability of every flavour along the way."""

# %% Model
# The state with the mass $m_j$ gets the phase $m_j^2 L/2E$ on the distance $L$ at the energy $E$. In the basis of the flavours the Hamiltonian is a complex
# matrix with the mixing matrix $U$, and $L/E$ takes the place of the time:
#
#     H_{\alpha\beta} = \sum_j U_{\alpha j} \frac{m_j^2}{2} U^*_{\beta j}
#
# Each flavour becomes one qubit, $|1\rangle$ if the neutrino has it. The matrix element between two flavours is a hop $(XX + YY)/2$ for its real part and
# $(YX - XY)/2$ for its imaginary part.
#
# The angles and mass differences in the program are rounded values of the global fit NuFIT 6.0 (arXiv:2410.05380) for the normal order of the masses. With $L$ in kilometres, $E$ in
# GeV and $m_j$ in electronvolts, the phase is $2.534 \, m_j^2 L/E$.

# %% Observable
# The measured value is the probability of finding the flavour $\beta$ after the distance $L$, if the neutrino started with the flavour $\alpha$:
#
#     P_{\alpha \to \beta} = \frac{1 - \langle Z_\beta \rangle}{2}

# %% Program
import numpy as np
import pathtube as pt

FLAVOURS = ["electron", "muon", "tau"]
START = 1                                                                # a muon neutrino
ANGLE_12, ANGLE_13, ANGLE_23, CP_PHASE = np.radians([33.7, 8.5, 48.5, 177])
MASSES_SQUARED = np.array([0, 7.49e-5, 2.534e-3])                        # in eV^2, from the lightest


def mixing_matrix():
    turn = lambda angle: (np.cos(angle), np.sin(angle))
    (c12, s12), (c13, s13), (c23, s23) = turn(ANGLE_12), turn(ANGLE_13), turn(ANGLE_23)
    phase = np.exp(1j * CP_PHASE)
    return (np.array([[1, 0, 0], [0, c23, s23], [0, -s23, c23]])
            @ np.array([[c13, 0, s13 / phase], [0, 1, 0], [-s13 * phase, 0, c13]])
            @ np.array([[c12, s12, 0], [-s12, c12, 0], [0, 0, 1]]))


mixing = mixing_matrix()
matrix = 2.534 * mixing @ np.diag(MASSES_SQUARED) @ mixing.conj().T

qubits = pt.Qubits(3)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
has_flavour = [(1 - z[flavour]) / 2 for flavour in range(3)]
hamiltonian = sum(matrix[i, i].real * has_flavour[i] for i in range(3))
for i, j in ((0, 1), (0, 2), (1, 2)):
    hamiltonian += matrix[i, j].real / 2 * (x[i] * x[j] + y[i] * y[j])
    hamiltonian += matrix[i, j].imag / 2 * (y[i] * x[j] - x[i] * y[j])


def probabilities(distance_over_energy):
    """Of the three flavours, at a distance in km divided by the energy in GeV."""
    start = qubits.computational_basis_state([int(flavour == START) for flavour in range(3)])
    evolution = pt.time_evolution(hamiltonian, distance_over_energy)
    return [pt.expectation(has_flavour[flavour], start, evolution).compute(target_error=1e-4).value
            for flavour in range(3)]


def exact(distance_over_energy):
    phases = np.exp(-2.534j * MASSES_SQUARED * distance_over_energy)
    return abs(mixing @ (phases * mixing[START].conj())) ** 2


if __name__ == "__main__":
    print(f"start: {FLAVOURS[START]} neutrino")
    print("L/E (km/GeV)   electron   muon    tau        exact")
    for ratio in (0, 100, 250, 500, 1000, 15000):
        print(f"{ratio:6d}         " + "{:.4f}    {:.4f}  {:.4f}     {:.4f}  {:.4f}  {:.4f}".format(
            *np.abs(probabilities(ratio)), *exact(ratio)))

# %% Check
# The exact columns are the formula for the oscillation of three flavours:
#
#     P_{\alpha \to \beta} = \left| \sum_j U_{\beta j} U^*_{\alpha j} \, e^{-i m_j^2 L / 2E} \right|^2
#
# The formula shares the mixing matrix with the program. It works with the three masses, for which the evolution is a phase, and the program works with the
# flavours, between which the neutrino hops. The three probabilities add up to 1, because there is always one neutrino.

# %% Change: Electron antineutrinos from a reactor
# For antineutrinos the sign of the phase $\delta$ is reversed. Starting from the electron flavour, a detector that is a few kilometres away sees only the small
# dip from $\theta_{13}$. For a reactor energy of 0.004 GeV, the last line is a distance of 60 km.
# - START = 1                                                                # a muon neutrino
# + START = 0                                                                # an electron antineutrino
# -     phase = np.exp(1j * CP_PHASE)
# +     phase = np.exp(-1j * CP_PHASE)

# %% Change: Neutrinos in matter
# In the earth the electron neutrino has an additional energy from the electrons around it, which is proportional to their density. The matrix is no longer diagonal
# for the three masses, so the exact columns now use its eigenvectors. The program is for a beam of 3 GeV in rock.
# - matrix = 2.534 * mixing @ np.diag(MASSES_SQUARED) @ mixing.conj().T
# + matrix = 2.534 * mixing @ np.diag(MASSES_SQUARED) @ mixing.conj().T
# + matrix[0, 0] += 2.534 * 1.52e-4 * 0.5 * 2.8 * 3                          # electrons, density, energy
# -     phases = np.exp(-2.534j * MASSES_SQUARED * distance_over_energy)
# -     return abs(mixing @ (phases * mixing[START].conj())) ** 2
# +     levels, states = np.linalg.eigh(matrix)
# +     phases = np.exp(-1j * levels * distance_over_energy)
# +     return abs(states @ (phases * states[START].conj())) ** 2

# %% Test
assert np.allclose(mixing @ mixing.conj().T, np.eye(3)) and np.allclose(matrix, matrix.conj().T)
for ratio in (35, 480, 2200, 16000):
    assert np.allclose(probabilities(ratio), exact(ratio), atol=1e-4)
