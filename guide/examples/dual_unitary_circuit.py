# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Quantum chaos in dual-unitary circuits"
# level = "recent"
# summary = "A signal that lives only on the edge of its light cone, as in an experiment with 91 qubits, published in 2026."
# find = "a circuit of custom two-qubit gates with entangled pairs at the start"
# system = "qubits of a processor"
# lattice = "chain"
# evolution = "circuit"
# observable = "single site"
# reference = "exact formula"
# size = "91 qubits"
# caption = '(a) Expectation value of $X$ for the first 13 qubits, for a kick $b$. The colours follow its square root. (b) The value on the edge of the light cone, where the number of the qubit equals the number of steps. Away from $b = \pi/4$ the Bell pairs give a value to qubits outside of the cone as well.'
# paper = "L. E. Fischer et al., Dynamical simulations of many-body quantum chaos on a quantum computer, Nature Physics 22, 302 (2026)"
# paper_url = "https://doi.org/10.1038/s41567-025-03144-9"
# ///
"""Exact results for chaotic circuits are rare. The gates of a dual-unitary circuit remain unitary when space and time change places, and some of its
correlation functions can therefore be computed exactly. A signal that starts on one qubit travels along the edge of the light cone and is found nowhere
else. An experiment on 91 qubits used this to test a processor. This program computes the same signal on the same circuit, at and away from the solvable
point."""

# %% Model
# Two-qubit gates act on the even bonds of a chain in one step and on the odd bonds in the next. Each gate is made of the terms of a kicked Ising
# model:
#
#     U = e^{-i h Z_1} \, e^{-i J Z_1 Z_2} \, e^{-i b (X_1 + X_2)} \, e^{-i J Z_1 Z_2} \, e^{-i h Z_1}
#
# It is dual-unitary for $J = b = \pi/4$ and any field $h$. Qubit 0 starts in the state $|+\rangle$, and all others in Bell pairs, which look
# completely random to any gate that touches only one of the two.

# %% Observable
# The signal is the expectation value of $X$ on the qubit $n$ after $t$ steps. At the solvable point it is known exactly:
#
#     \langle X_n(t) \rangle = \begin{cases} \cos(2h)^t & n = t \\ 0 & n \neq t \end{cases}

# %% Program
import numpy as np
import pathtube as pt

QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1

X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])


def exponential(angle, product):
    """exp(-i angle P) for a product P of Pauli matrices."""
    return np.cos(angle) * np.eye(len(product)) - 1j * np.sin(angle) * product


def circuit(steps):
    field = np.kron(exponential(FIELD, Z), np.eye(2))
    ising = exponential(COUPLING, np.kron(Z, Z))
    kicks = np.kron(exponential(KICK, X), exponential(KICK, X))
    matrix = field @ ising @ kicks @ ising @ field

    gates = [pt.gates.hadamard(0)]
    for first in range(1, QUBITS - 1, 2):
        gates += [pt.gates.hadamard(first), pt.gates.controlled_not(first, first + 1)]
    for step in range(steps):
        gates += [pt.gates.unitary(matrix, first, first + 1)
                  for first in range(step % 2, QUBITS - 1, 2)]
    return pt.Circuit(gates)


def signal(qubit, steps):
    """The expectation value of X on this qubit."""
    qubits = pt.Qubits(QUBITS)
    return pt.expectation(qubits.pauli_x[qubit], qubits.all_zeros(), circuit(steps))


if __name__ == "__main__":
    print("steps   qubits that matter   on the edge   cos(2h)^t   one qubit inside")
    for steps in (1, 3, 6, 9, 12):
        needed = signal(steps, steps).simulation_plan().active_qubits
        edge = signal(steps, steps).compute()
        inside = signal(steps - 1, steps).compute()
        formula = np.cos(2 * FIELD) ** steps
        print(f"{steps:<7} {needed:<20} {edge.value:+.6f}     {formula:+.6f}   {inside.value:+.6f}")

# %% Check
# The formula is Eq. (2) of the paper. It follows from drawing the circuit as a diagram and removing gates from all four sides, and shares only the
# definition of the gates with this program. All five values on the edge agree with it to six digits, and the signal inside vanishes.
#
# PathTube keeps the complete state of the qubits that influence the measured one, so the estimated error is 0. Their number grows by about two with every
# step, and twelve steps fit into the default memory of 4 GB. The experiment goes up to 45 steps, where far too many qubits matter for a complete state.

# %% Change: Kick away from the solvable point
# The experiment also varies $b$, where no formula exists. The signal leaves the edge of the light cone, and the Bell pairs produce a value of their own
# even on qubits outside of it.
# - QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1
# + QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4 + 0.1, 0.1

# %% Change: No field
# The field $h$ sets how fast the signal fades. At $h = 0$ all gates are Clifford gates, and it does not fade at all.
# - QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.1
# + QUBITS, COUPLING, KICK, FIELD = 91, np.pi / 4, np.pi / 4, 0.0

# %% Change: Random gates
# Any unitary $4 \times 4$ matrix can take the place of the kicked Ising gate. A random one has no solvable point, and the formula no longer applies.
# -     matrix = field @ ising @ kicks @ ising @ field
# +     generator = np.random.default_rng(3)
# +     real, imaginary = generator.normal(size=(2, 4, 4))
# +     matrix, _ = np.linalg.qr(real + 1j * imaginary)

# %% Test
assert signal(12, 12).compute().estimated_error == 0
for steps in (2, 5, 8, 11):
    for qubit in range(max(0, steps - 2), steps + 2):
        expected = np.cos(2 * FIELD) ** steps if qubit == steps else 0
        assert abs(signal(qubit, steps).compute().value - expected) < 1e-9
