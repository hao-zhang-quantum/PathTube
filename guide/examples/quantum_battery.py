# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Kicked quantum battery"
# level = "recent"
# summary = "The energy that a ring of 104 qubits stores when it is charged by a sequence of kicks, with an exact formula from 2026."
# find = "a ring of qubits, or a Floquet circuit with a known solution"
# system = "qubits of a processor"
# lattice = "ring"
# evolution = "circuit"
# observable = "single site"
# reference = "exact formula"
# size = "104 qubits"
# caption = '(a) Stored energy per qubit after every cycle, for all strengths $J$ of the coupling and $b = -\pi/4$. The dashed line marks the cycle of (b). (b) The energy after this cycle. At $J = \pi/4$ the battery is half full after each of the cycles shown.'
# paper = "S. V. Romero, X. Chen, Y. Ban, Kicked-Ising Quantum Battery, Phys. Rev. Lett. 137, 050404 (2026)"
# paper_url = "https://doi.org/10.1103/j35s-xv5k"
# ///
"""A quantum battery stores energy in many qubits that are charged together. A paper of 2026 charges a ring of 104 qubits by kicks, gives an exact formula for
the energy, and runs the circuit on a quantum processor. This program computes the energy of the same ring after each kick."""

# %% Model
# One cycle couples all neighbours on the ring and then turns every qubit:
#
#     U = \exp\left( -i b \sum_i X_i \right) \exp\left( -i J \sum_i Z_i Z_{i+1} \right)
#
# The paper writes the same model with X and Z exchanged.

# %% Observable
# The energy of the battery is that of the turning field, and the battery is empty if all qubits are in the lowest state of $X$. All qubits of the
# ring are equivalent, so a single one gives the stored energy per qubit:
#
#     \frac{E}{N} = \frac{1}{N} \sum_i \frac{1 + \langle X_i \rangle}{2} = \frac{1 + \langle X_0 \rangle}{2}
#
# It is 0 for the empty and 1 for the full battery.

# %% Program
import numpy as np
import pathtube as pt

QUBITS = 104
KICK = -0.7
CYCLES = (1, 2, 3, 4, 8, 12)

ring = pt.Lattice([(i, (i + 1) % QUBITS) for i in range(QUBITS)])
qubits = pt.Qubits(ring)
empty = qubits.product_state([[1, -1]] * QUBITS)        # the lowest state of X on every qubit


def stored_energy(cycles, coupling):
    cycle = [pt.gates.rotation_zz(i, j, 2 * coupling) for i, j in ring.bonds]
    cycle += [pt.gates.rotation_x(i, 2 * KICK) for i in range(QUBITS)]
    energy = (1 + qubits.pauli_x[0]) / 2                # the same on every qubit
    return pt.expectation(energy, empty, pt.Circuit(cycles * cycle))


def exact(cycles, coupling):
    momenta = np.pi / QUBITS * np.arange(1, QUBITS, 2)
    cosine = (np.cos(2 * KICK) * np.cos(2 * coupling)
              + np.sin(2 * KICK) * np.sin(2 * coupling) * np.cos(momenta))
    angle = np.arccos(cosine)
    waves = np.sin(momenta) ** 2 * np.sin(cycles * angle) ** 2 / np.sin(angle) ** 2
    return np.sin(2 * coupling) ** 2 * np.mean(waves)


if __name__ == "__main__":
    print("cycles   qubits that matter   E/N at J = 0.5   exact")
    for cycles in CYCLES:
        problem = stored_energy(cycles, 0.5)
        needed = problem.simulation_plan().active_qubits
        print(f"{cycles:2d}       {needed:<20} {problem.compute().value:.6f}"
              f"         {exact(cycles, 0.5):.6f}")

# %% Check
# The exact column is the formula of the paper, which adds up the energies of 104 free fermions. It shares the definition of the circuit with PathTube and nothing else. In each cycle
# the energy of a qubit becomes dependent on one more neighbour on either side, so that 25 of the 104 qubits matter after twelve cycles, and PathTube
# follows their complete state. Its estimated error is 0 in this case.

# %% Change: The self-dual point
# At $J = \pi/4$ and $b = -\pi/4$ the circuit looks the same if space and time are exchanged. The battery then stores exactly one half of its
# capacity after each of the first 51 cycles. It is full after cycle 52, when the influence of a qubit has gone around the ring, and empty after 104 cycles.
# - KICK = -0.7
# + KICK = -np.pi / 4
# -     print("cycles   qubits that matter   E/N at J = 0.5   exact")
# +     print("cycles   qubits that matter   E/N at J = π/4   exact")
# -         problem = stored_energy(cycles, 0.5)
# +         problem = stored_energy(cycles, np.pi / 4)
# -         print(f"{cycles:2d}       {needed:<20} {problem.compute().value:.6f}"
# -               f"         {exact(cycles, 0.5):.6f}")
# +         print(f"{cycles:2d}       {needed:<20} {problem.compute().value:.6f}"
# +               f"         {exact(cycles, np.pi / 4):.6f}")

# %% Change: Additional fields
# A field along z on every qubit destroys the free fermions, and the formula does not apply any more. The program needs one more line.
# -     energy = (1 + qubits.pauli_x[0]) / 2                # the same on every qubit
# +     cycle += [pt.gates.rotation_z(i, 0.4) for i in range(QUBITS)]
# +     energy = (1 + qubits.pauli_x[0]) / 2

# %% Test
for cycles, coupling in ((3, 0.2), (6, 0.5), (10, 1.1)):
    assert abs(stored_energy(cycles, coupling).compute().value - exact(cycles, coupling)) < 1e-9
