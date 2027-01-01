# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Digital quantum magnetism"
# level = "recent"
# summary = "The first steps of an Ising magnet on a torus of 56 qubits, as on a trapped-ion quantum computer in 2026."
# find = "a lattice with periodic boundaries, such as a torus, or Trotter steps as a circuit"
# system = "qubits of a processor"
# lattice = "square torus"
# evolution = "circuit"
# observable = "single site"
# reference = "separate NumPy program"
# size = "56 qubits"
# caption = '(a) Magnetization for every field $h$ and first angle of the spins. The dashed line is the field of (b). (b) The magnetization at $h = 2|J|$.'
# paper = "R. Haghshenas et al., Digital quantum magnetism on a trapped-ion quantum computer, Nature 653, 56 (2026)"
# paper_url = "https://doi.org/10.1038/s41586-026-10445-3"
# ///
"""Quantum computers imitate the continuous evolution of a magnet by many short steps. In 2026 a processor with 56 trapped ions took steps short enough to
see how an Ising magnet in two dimensions comes to thermal equilibrium. Its first steps can be computed exactly, and they are the
natural test before the longer circuits. This program does it on the same lattice with the same angles."""

# %% Model
# The spins sit on a square lattice with 7 rows and 8 columns that is closed to a torus:
#
#     H = J \sum_{\langle ij \rangle} Z_i Z_j + h \sum_i X_i
#
# with $J = -1$ and $h = 2$. One step of length $\delta = 0.25$ is the second-order formula
#
#     U = e^{-i \delta H_X / 2} \, e^{-i \delta H_{ZZ}} \, e^{-i \delta H_X / 2}
#
# All spins start in $\cos(\theta/2) \, |0\rangle + \sin(\theta/2) \, |1\rangle$. The angle $\theta = -\pi/6$ has the lowest energy of these states,
# and the experiment also starts from an angle that is larger by $2\pi/9$ and has more energy.

# %% Observable
# The magnetization is the average of $Z$ over all spins. Every site of the torus is equivalent, so a single spin has the same value:
#
#     m = \frac{1}{56} \sum_i \langle Z_i \rangle = \langle Z_0 \rangle

# %% Program
import numpy as np
import pathtube as pt

ROWS, COLUMNS = 7, 8
COUPLING, FIELD, STEP = -1.0, 2.0, 0.25
COLD, WARM = -np.pi / 6, -np.pi / 6 + 2 * np.pi / 9


def site(row, column):
    return row % ROWS * COLUMNS + column % COLUMNS


places = [(row, column) for row in range(ROWS) for column in range(COLUMNS)]
torus = pt.Lattice([(site(row, column), site(row, column + 1)) for row, column in places]
                   + [(site(row, column), site(row + 1, column)) for row, column in places])
qubits = pt.Qubits(torus)
MEASURED = site(0, 0)                                   # all spins of a torus are alike


def magnetization(steps, angle):
    half = [pt.gates.rotation_x(spin, STEP * FIELD) for spin in range(len(torus))]
    couplings = [pt.gates.rotation_zz(i, j, 2 * STEP * COUPLING) for i, j in torus.bonds]
    circuit = pt.Circuit(steps * (half + couplings + half))
    start = qubits.product_state([[np.cos(angle / 2), np.sin(angle / 2)]] * len(torus))
    return pt.expectation(qubits.pauli_z[MEASURED], start, circuit)


def exact(steps, angle):
    """The same from a state vector for all spins up to `steps` bonds away."""
    near = {MEASURED}
    for _ in range(steps):
        near |= {spin for bond in torus.bonds if near & set(bond) for spin in bond}
    near = sorted(near)
    states, energy = np.arange(2 ** len(near)), 0
    spin = lambda i: 1 - 2 * (states >> near.index(i) & 1).astype("f4")
    for i, j in torus.bonds:
        if i in near and j in near:
            energy = energy + spin(i) * spin(j)
    phases = np.exp(-1j * STEP * COUPLING * energy).astype("c8")

    def turned(state, matrix):                          # the same matrix for every spin, five at once
        for first in range(0, len(near), 5):
            several = np.eye(1)
            for _ in near[first:first + 5]:
                several = np.kron(several, matrix)
            state = (several.astype("c8") @ state.reshape(len(several), -1)).T.ravel()
        return state

    cos, sin = np.cos(STEP * FIELD / 2), np.sin(STEP * FIELD / 2)
    half = np.array([[cos, -1j * sin], [-1j * sin, cos]])
    state = turned(np.eye(1, len(states), dtype="c8")[0],
                   np.array([[np.cos(angle / 2), 0], [np.sin(angle / 2), 1]]))
    for _ in range(steps):
        state = turned(phases * turned(state, half), half)
    return float(np.sum(np.abs(state) ** 2 * spin(MEASURED)))


if __name__ == "__main__":
    print("steps   qubits that matter   first angle   <Z>        exact")
    for steps in (1, 2, 3):
        for name, angle in (("cold", COLD), ("warm", WARM)):
            problem = magnetization(steps, angle)
            needed = problem.simulation_plan().active_qubits
            print(f"{steps}       {needed:<20} {name}          {problem.compute().value:.5f}    "
                  f"{exact(steps, angle):.5f}")

# %% Check
# In each step a spin is influenced by its neighbours only. After three steps the magnetization therefore depends on 25 of the 56 spins, and PathTube
# follows their complete state. The exact column is a separate NumPy program for the same 25 spins. It shares the list of bonds and the angles with PathTube.
#
# The paper reports that the magnet stays ordered from the cold state, and that the warm one is close to the transition and difficult for all classical methods. Its longest
# circuits have 20 steps. This version of PathTube does not follow them with a small error.

# %% Change: Four steps
# One more step needs 38 spins, too many for a complete state. PathTube then averages over random signs or keeps only the important configurations and states an estimated error.
# -     print("steps   qubits that matter   first angle   <Z>        exact")
# -     for steps in (1, 2, 3):
# -         for name, angle in (("cold", COLD), ("warm", WARM)):
# -             problem = magnetization(steps, angle)
# -             needed = problem.simulation_plan().active_qubits
# -             print(f"{steps}       {needed:<20} {name}          {problem.compute().value:.5f}    "
# -                   f"{exact(steps, angle):.5f}")
# +     result = magnetization(4, COLD).compute(target_error=0.02)
# +     print(f"after 4 steps from the cold state: {result.value:.3f} ± {result.estimated_error:.3f}")

# %% Change: Order between neighbours
# The energy of the couplings follows from the correlation of two neighbours. It touches more spins than a single site, so two steps are shown.
# -     return pt.expectation(qubits.pauli_z[MEASURED], start, circuit)
# +     z = qubits.pauli_z
# +     return pt.expectation(z[MEASURED] * z[MEASURED + 1], start, circuit)
# -     print("steps   qubits that matter   first angle   <Z>        exact")
# -     for steps in (1, 2, 3):
# +     print("steps   qubits that matter   first angle   <Z Z>")
# +     for steps in (0, 1, 2):
# -             print(f"{steps}       {needed:<20} {name}          {problem.compute().value:.5f}    "
# -                   f"{exact(steps, angle):.5f}")
# +             print(f"{steps}       {needed:<20} {name}          {problem.compute().value:.5f}")

# %% Test
for steps, angle in ((1, 0.3), (2, 1.2), (3, WARM)):
    assert abs(magnetization(steps, angle).compute().value - exact(steps, angle)) < 1e-4
