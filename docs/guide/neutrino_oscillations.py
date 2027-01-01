# /// script
# dependencies = ["pathtube"]
# ///
"""A muon neutrino leaves an accelerator and arrives as a tau neutrino at a detector several hundred kilometres away. The three flavours are sums of three
states with different masses, whose phases grow at different rates. This program computes the probability of every flavour along the way."""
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
