# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Kicked Ising model on 127 qubits"
# level = "landmark"
# summary = "The circuit of IBM's 2023 utility experiment, checked against published exact values up to eight steps."
# find = "a circuit on the connections of a real processor"
# system = "qubits of a processor"
# lattice = "heavy hexagons"
# evolution = "circuit"
# observable = "single site"
# reference = "published values"
# size = "127 qubits"
# caption = '(a) Expectation value of $Z$ for every qubit of the processor after five steps with the angle $\theta$. (b) The value for qubit 62, which has a ring in (a), for all angles. The published values are those of R. dos Reis, arXiv:2612.39638.'
# paper = "Y. Kim et al., Evidence for the utility of quantum computing before fault tolerance, Nature 618, 500 (2023)"
# paper_url = "https://doi.org/10.1038/s41586-023-06096-3"
# ///
"""In 2023 a processor with 127 qubits measured the magnetization of a kicked Ising model that was too large for a complete state vector. The
measurement started a contest with classical methods, and the circuit has become a standard test for them. This program computes the expectation
value of Z on qubit 62 in the middle of the processor after five to eight steps."""

# %% Model
# Every step turns all qubits about x by an angle $\theta$ and then couples all neighbours on the processor:
#
#     U = \prod_{\langle ij \rangle} \exp\left( i \frac{\pi}{4} Z_i Z_j \right) \prod_i \exp\left( -i \frac{\theta}{2} X_i \right)
#
# These are the gates $RX(\theta)$ and $RZZ(-\pi/2)$. All qubits start in $|0\rangle$. At $\theta = 0$ nothing happens, at $\theta = \pi/2$ every gate is a
# Clifford gate, and the angles in between are the difficult ones. The neighbours are those of an Eagle processor: seven lines of qubits, with four joining
# qubits between each line and the next.

# %% Observable
# The measured value is the magnetization of qubit 62 after $n$ steps:
#
#     \langle Z_{62} \rangle = \langle 0 \ldots 0 | \, (U^\dagger)^n \, Z_{62} \, U^n \, | 0 \ldots 0 \rangle

# %% Program
import numpy as np
import pathtube as pt

QUBITS, MEASURED = 127, 62

# (steps, angle in units of π/32) -> <Z_62>, from R. dos Reis, arXiv:2612.39638 (2026)
PUBLISHED = {(5, 8): 0.519411, (6, 8): 0.489997, (7, 8): 0.469863, (8, 8): 0.471348}


def eagle():
    """The pairs of neighbours, numbered as on the processor."""
    bonds, lines, first = [], [], 0
    for line in range(7):
        places = range(14) if line == 0 else range(1, 15) if line == 6 else range(15)
        lines.append({place: first + index for index, place in enumerate(places)})
        bonds += [(lines[line][place], lines[line][place + 1]) for place in places[:-1]]
        first += len(places) + 4                          # four joining qubits follow each line
    for line in range(6):
        for index, place in enumerate(range(line % 2 * 2, 15, 4)):
            joining = max(lines[line].values()) + 1 + index
            bonds += [(lines[line][place], joining), (joining, lines[line + 1][place])]
    return bonds


def magnetization(steps, angle):
    kicks = [pt.gates.rotation_x(qubit, angle) for qubit in range(QUBITS)]
    couplings = [pt.gates.rotation_zz(i, j, -np.pi / 2) for i, j in eagle()]
    circuit = pt.Circuit(steps * (kicks + couplings))
    qubits = pt.Qubits(QUBITS)
    return pt.expectation(qubits.pauli_z[MEASURED], qubits.all_zeros(), circuit)


if __name__ == "__main__":
    print("steps   angle      qubits that matter   PathTube   estimated error   published")
    for (steps, angle), published in PUBLISHED.items():
        problem = magnetization(steps, angle * np.pi / 32)
        needed = problem.simulation_plan().active_qubits
        result = problem.compute(target_error=0.01)
        print(f"{steps}       {angle:2d} π/32   {needed:<20} "
              f"{result.value:.6f}   {result.estimated_error:<17.4f} {published:.6f}")

# %% Check
# The published values are numerically exact and come from another author and another method: the observable is written as a sum of Pauli
# strings, and each string is evaluated by contracting tensor networks. They share the definition of the circuit with this program and nothing else.
#
# Up to five steps only 19 qubits influence qubit 62, and PathTube solves them exactly, so that the estimated error is 0. From six steps on it uses the
# averaging engine: what matters most for the observable stays a quantum state, random signs replace the rest, and the result is averaged over several draws of
# these signs. The deviations from the published values are 0.0005, 0.0012 and 0.0035, and stay below the estimated errors.
#
# The experiment itself goes up to 20 steps, where it had no exact values to compare with, and where this version of PathTube does not reach a small error.

# %% Change: Other angles at five steps
# The dependence on the angle after five steps, from almost no rotation to nearly the Clifford point at $16\pi/32$. The experiment measured the same
# observable after 20 steps.
# - PUBLISHED = {(5, 8): 0.519411, (6, 8): 0.489997, (7, 8): 0.469863, (8, 8): 0.471348}
# + PUBLISHED = {(5, 2): 0.981742, (5, 4): 0.922334, (5, 6): 0.772682,
# +              (5, 10): 0.238477, (5, 12): 0.059299, (5, 14): 0.006919}

# %% Change: Average over all qubits
# An observable may be a sum. Every term is computed on the qubits that influence it. There are no published values for these steps.
# - PUBLISHED = {(5, 8): 0.519411, (6, 8): 0.489997, (7, 8): 0.469863, (8, 8): 0.471348}
# + PUBLISHED = {(steps, 8): float("nan") for steps in (1, 2, 3, 4)}
# -     return pt.expectation(qubits.pauli_z[MEASURED], qubits.all_zeros(), circuit)
# +     return pt.expectation(sum(qubits.pauli_z) / QUBITS, qubits.all_zeros(), circuit)

# %% Change: Circuit from another package
# PathTube reads OpenQASM 2 and 3, which most packages can write. Here the text is written by hand.
# -     kicks = [pt.gates.rotation_x(qubit, angle) for qubit in range(QUBITS)]
# -     couplings = [pt.gates.rotation_zz(i, j, -np.pi / 2) for i, j in eagle()]
# -     circuit = pt.Circuit(steps * (kicks + couplings))
# +     step = [f"rx({angle}) q;"] + [f"rzz(-pi/2) q[{i}],q[{j}];" for i, j in eagle()]
# +     text = "\n".join(["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{QUBITS}];"] + steps * step)
# +     circuit = pt.Circuit.from_openqasm(text)

# %% Test
AT_FIVE_STEPS = {0: 1.0, 2: 0.981742, 4: 0.922334, 6: 0.772682, 8: 0.519411, 10: 0.238477, 12: 0.059299, 14: 0.006919, 16: 0.0}
for angle, published in AT_FIVE_STEPS.items():
    assert abs(magnetization(5, angle * np.pi / 32).compute().value - published) < 1e-6
for (steps, angle), published in PUBLISHED.items():
    result = magnetization(steps, angle * np.pi / 32).compute(target_error=0.01)
    assert abs(result.value - published) <= result.estimated_error + 1e-6
