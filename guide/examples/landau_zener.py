# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Landau-Zener transition"
# level = "basics"
# summary = "A slow sweep through an avoided crossing keeps the system in its ground state, and a fast one excites it."
# find = "a time-dependent Hamiltonian that is swept from one value to another"
# system = "a single spin"
# lattice = "none"
# evolution = "time-dependent Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "1 qubit"
# caption = '(a) Probability of the excited state while the energy difference is swept with the speed $v$ through the crossing at $t = 0$. (b) The probability at the end of the sweep.'
# ///
"""Two energy levels approach each other, avoid a crossing by a gap, and separate again. Whether a system follows the lower level or jumps to the upper one
depends on how fast it is driven through. The same competition decides about chemical reactions, molecules made from cold atoms, and quantum annealers.
This program sweeps a two-level system through the crossing and computes the probability that it ends up in the excited state."""

# %% Model
# The energy difference of the two states changes with the constant speed $v$ from large negative to large positive values, and a coupling $\Delta$
# opens a gap at the crossing:
#
#     H(t) = \frac{v t}{2} Z + \frac{\Delta}{2} X, \qquad -T \le t \le T
#
# At every moment the energies are $\pm \frac{1}{2} \sqrt{(vt)^2 + \Delta^2}$. The system starts in the ground state of $H(-T)$.

# %% Observable
# The probability of ending in the excited state of $H(T)$ is the expectation value of the projector on this state:
#
#     P = \frac{1 + \cos\alpha \, \langle Z \rangle + \sin\alpha \, \langle X \rangle}{2}, \qquad \tan\alpha = \frac{\Delta}{vT}

# %% Program
import numpy as np
import pathtube as pt

GAP, HALF_TIME = 1.0, 20.0

qubits = pt.Qubits(1)
x, z = qubits.pauli_x[0], qubits.pauli_z[0]


def excited(speed):
    """The probability of the excited state at the end of the sweep."""
    def hamiltonian(t):                                   # t runs from 0 to 2T
        return speed * (t - HALF_TIME) / 2 * z + GAP / 2 * x

    start, end = np.arctan2(GAP, -speed * HALF_TIME), np.arctan2(GAP, speed * HALF_TIME)
    ground_state = qubits.product_state([[-np.sin(start / 2), np.cos(start / 2)]])
    projector = (1 + np.cos(end) * z + np.sin(end) * x) / 2
    sweep = pt.time_evolution(hamiltonian, 2 * HALF_TIME, time_step=0.01)
    return pt.expectation(projector, ground_state, sweep).compute(target_error=1e-3)


def exact(speed):
    """The Landau-Zener formula, for a sweep that takes forever."""
    return np.exp(-np.pi * GAP ** 2 / (2 * speed))


if __name__ == "__main__":
    print("speed    PathTube   exact")
    for speed in (0.5, 1.0, 2.0, 5.0):
        print(f"{speed:.1f} Δ²   {excited(speed).value:.5f}    {exact(speed):.5f}")

# %% Check
# The last column is the formula of Landau, Zener, Stückelberg and Majorana from 1932. It follows from the exact solution of the Schrödinger equation with
# parabolic cylinder functions, for a sweep from $-\infty$ to $\infty$:
#
#     P = \exp\left( -\frac{\pi \Delta^2}{2 v} \right)
#
# It shares only the Hamiltonian with the program. The agreement is limited by the finite duration of the sweep. The differences of up to 0.0001
# become smaller if `HALF_TIME` grows.

# %% Change: States that do not follow the field
# If the sweep starts in $|0\rangle$ and the measurement at the end asks for $|0\rangle$, and not for the energy levels, the result oscillates with the duration
# of the sweep and converges much more slowly to the formula. The reason is that $|0\rangle$ contains a part of both levels at every finite time.
# -     start, end = np.arctan2(GAP, -speed * HALF_TIME), np.arctan2(GAP, speed * HALF_TIME)
# +     start, end = np.pi, 0.0

# %% Change: A sweep back and forth
# Two passages through the crossing interfere. Depending on the phase that the system collects between them, the excited state is reached with a
# probability between 0 and $4P(1 - P)$, and the exact column does not apply.
# -         return speed * (t - HALF_TIME) / 2 * z + GAP / 2 * x
# +         return speed * (HALF_TIME / 2 - abs(t - HALF_TIME)) / 2 * z + GAP / 2 * x
# -     start, end = np.arctan2(GAP, -speed * HALF_TIME), np.arctan2(GAP, speed * HALF_TIME)
# +     start = end = np.arctan2(GAP, -speed * HALF_TIME / 2)

# %% Test
for speed in (0.7, 3.0):
    assert abs(excited(speed).value - exact(speed)) < 1e-3

# The same sweep with matrices of two rows and columns, which has no error from its finite duration
speed, step = 1.0, 0.002
state, end = np.array([-np.sin(np.arctan2(GAP, -speed * HALF_TIME) / 2), np.cos(np.arctan2(GAP, -speed * HALF_TIME) / 2)], complex), np.arctan2(GAP, speed * HALF_TIME)
for t in np.arange(-HALF_TIME + step / 2, HALF_TIME, step):
    rate = np.hypot(speed * t, GAP)
    matrix = np.array([[speed * t, GAP], [GAP, -speed * t]]) / rate
    state = np.cos(rate * step / 2) * state - 1j * np.sin(rate * step / 2) * matrix @ state
upper = np.array([np.cos(end / 2), np.sin(end / 2)])
assert abs(abs(upper @ state) ** 2 - excited(speed).value) < 1e-4
