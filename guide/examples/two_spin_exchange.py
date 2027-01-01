# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Exchange between two spins"
# level = "basics"
# summary = "Two opposite spins with an exchange interaction swap their directions back and forth, because the pair is a sum of a singlet and a triplet."
# find = "two coupled spins, singlet and triplet states, or a calculation that starts from an entangled pair"
# system = "two spins"
# lattice = "none"
# evolution = "constant Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "2 spins"
# caption = '(a) $z$ component of the first spin against the time and the difference $b$ of the fields at the two spins. The dashed line marks the value of $b$ in (b). (b) The same quantity for one value of $b$.'
# ///
"""One spin points up and its neighbour points down. The exchange interaction between them swaps the two directions, and swaps them back after twice the
time. The frequency is the energy difference between the singlet and the triplet state of the pair."""

# %% Model
# Two spins $\mathbf{S}_1$ and $\mathbf{S}_2$ with an exchange interaction $J$ have the Hamiltonian
#
#     H = J \, \mathbf{S}_1 \cdot \mathbf{S}_2
#
# The singlet has the energy $-3J/4$ and each of the three triplet states has $J/4$. The state with one spin up and one spin down is the sum of the singlet
# and one triplet state. Their phases differ by $Jt$ after the time $t$, and at $t = \pi/J$ the sum has turned into the state with both spins reversed.

# %% Observable
# The z components of both spins are measured, and the square of the total spin, which the exchange interaction conserves:
#
#     \langle S_1^z \rangle = \frac{\langle Z_1 \rangle}{2}, \qquad \langle S_2^z \rangle = \frac{\langle Z_2 \rangle}{2}, \qquad \langle (\mathbf{S}_1 + \mathbf{S}_2)^2 \rangle = \frac{3}{2} + 2 \, \langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle

# %% Program
import numpy as np
import pathtube as pt

EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0

qubits = pt.Qubits(2)
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
product = (x[0] * x[1] + y[0] * y[1] + z[0] * z[1]) / 4                  # S_1 . S_2
hamiltonian = EXCHANGE * product + FIELD_DIFFERENCE / 4 * (z[0] - z[1])

up_down = qubits.computational_basis_state([0, 1])
observables = [z[0] / 2, z[1] / 2, 3 / 2 + 2 * product]                  # S_1z, S_2z, total spin


def measured(time):
    evolution = pt.time_evolution(hamiltonian, time)
    return [pt.expectation(observable, up_down, evolution).compute(target_error=1e-4).value
            for observable in observables]


def exact(time):
    """The z component of the first spin."""
    frequency = np.hypot(EXCHANGE, FIELD_DIFFERENCE)
    return 0.5 - (EXCHANGE / frequency * np.sin(frequency * time / 2)) ** 2


if __name__ == "__main__":
    print("J t/pi   first spin   exact     second spin   total spin squared")
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0, 2.0):
        time = fraction * np.pi / EXCHANGE
        first, second, squared = np.round(measured(time), 6) + 0.0
        print(f"{fraction:.2f}     {first:7.4f}     {exact(time):7.4f}     {second:7.4f}       {squared:.4f}")

# %% Check
# The exact column follows from the two energies, without any calculation on a computer:
#
#     \langle S_{1z} \rangle = \frac{1}{2} \cos J t
#
# The sum of the two $z$ components stays 0. The square of the total spin stays 1, half way between the 0 of the singlet and the 2 of the triplet, because
# the exchange interaction does not change the share of either.

# %% Change: Field difference between the spins
# A field difference $b$ between the two spins makes the energies of up-down and down-up different. The oscillation becomes faster and no longer complete.
# - EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0
# + EXCHANGE, FIELD_DIFFERENCE = 1.0, 1.0

# %% Change: Singlet at the start
# The singlet is not a product state, so three gates prepare it. Without a field difference it would not change at all. With one it turns into a
# triplet and back. The formula now gives the probability of the singlet, $1/4 - \langle \mathbf{S}_1 \cdot \mathbf{S}_2 \rangle$.
# - EXCHANGE, FIELD_DIFFERENCE = 1.0, 0.0
# + EXCHANGE, FIELD_DIFFERENCE = 1.0, 1.0
# - observables = [z[0] / 2, z[1] / 2, 3 / 2 + 2 * product]                  # S_1z, S_2z, total spin
# + observables = [1 / 4 - product, z[1] / 2, 3 / 2 + 2 * product]           # singlet, S_2z, total spin
# + singlet = pt.Circuit([pt.gates.hadamard(0), pt.gates.controlled_not(0, 1), pt.gates.pauli_z(0)])
# -     evolution = pt.time_evolution(hamiltonian, time)
# +     evolution = singlet.then(pt.time_evolution(hamiltonian, time))
# -     """The z component of the first spin."""
# +     """The probability of the singlet."""
# -     return 0.5 - (EXCHANGE / frequency * np.sin(frequency * time / 2)) ** 2
# +     return 1 - (FIELD_DIFFERENCE / frequency * np.sin(frequency * time / 2)) ** 2
# -     print("J t/pi   first spin   exact     second spin   total spin squared")
# +     print("J t/pi   singlet      exact     second spin   total spin squared")

# %% Test
for time in (0.3, 1.0, 4.0, 9.0):
    first, second, squared = measured(time)
    assert abs(first - exact(time)) < 1e-4 and abs(first + second) < 1e-4 and abs(squared - 1) < 1e-4
