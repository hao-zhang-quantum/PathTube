# /// script
# dependencies = ["pathtube"]
#
# [tool.guide]
# title = "Adiabatic turning and the Berry phase"
# level = "basics"
# summary = "A spin follows a magnetic field that turns slowly, and comes back with a phase that depends only on the solid angle of the field's path."
# find = "a Hamiltonian that changes slowly, an adiabatic process, or a phase measured by interference"
# system = "two spins"
# lattice = "none"
# evolution = "time-dependent Hamiltonian"
# observable = "single site"
# reference = "exact formula"
# size = "2 spins"
# caption = '(a) Probability that the spin still points along the field after one turn, for the time $T$ of the turn and the angle of the cone. (b) The interference signal, with the value that the Berry phase gives for a very slow turn.'
# ///
"""A magnetic field turns once around a cone and is back at its first direction. If it turns slowly, the spin follows it, which is the adiabatic theorem.
The state then has an additional phase that depends only on the cone, and a second spin makes this phase visible."""

# %% Model
# The field has the strength $B$ and the angle $\theta$ to the $z$ axis, and its direction $\mathbf{n}(t)$ turns around this axis once in the time
# $T$. The spin starts along the field. After a slow turn its state has the Berry phase $\gamma$, which is half the solid angle of the cone:
#
#     H(t) = -\frac{B}{2} \, \mathbf{n}(t) \cdot (X, Y, Z), \qquad \gamma = \mp \pi (1 - \cos\theta)
#
# The sign belongs to the two directions of the turn. A phase is visible only in an interference. So a second spin, the pointer, decides the
# direction: the field turns to the left if the pointer is $|0\rangle$ and to the right if it is $|1\rangle$. The term with $Y$ then contains the $Z$
# of the pointer. The pointer starts in the sum of both states.

# %% Observable
# The phase from the energy is the same for both directions. After one slow turn, the pointer therefore shows the difference of the two Berry phases:
#
#     \langle X_{\mathrm{pointer}} \rangle = \cos(2\gamma)
#
# The second value is the probability that the spin still points along the field, which is 1 for a slow turn:
#
#     P_{\mathrm{along}} = \frac{1 + \langle \mathbf{n} \cdot (X, Y, Z) \rangle}{2}

# %% Program
import numpy as np
import pathtube as pt

FIELD, CONE = 1.0, np.pi / 4

qubits = pt.Qubits(2)                                                    # the pointer and the spin
x, y, z = qubits.pauli_x, qubits.pauli_y, qubits.pauli_z
start = qubits.product_state([[np.sqrt(0.5), np.sqrt(0.5)], [np.cos(CONE / 2), np.sin(CONE / 2)]])
along_the_field = np.sin(CONE) * x[1] + np.cos(CONE) * z[1]              # at the start and at the end


def one_turn(duration):
    """Interference signal, and probability that the spin is still along the field."""
    def hamiltonian(time):
        angle = 2 * np.pi * time / duration
        return -FIELD / 2 * (np.cos(CONE) * z[1] + np.sin(CONE) * np.cos(angle) * x[1]
                             + np.sin(CONE) * np.sin(angle) * z[0] * y[1])

    evolution = pt.time_evolution(hamiltonian, duration, time_step=0.05 / FIELD)
    return [pt.expectation(observable, start, evolution).compute(target_error=2e-3).value
            for observable in (x[0], (1 + along_the_field) / 2)]


def exact(duration):
    """From the frame that turns with the field, in which the Hamiltonian is constant."""
    spin = np.array([np.cos(CONE / 2), np.sin(CONE / 2)])
    final = []
    for direction in (1, -1):
        sideways = FIELD / 2 * np.sin(CONE)
        upwards = FIELD / 2 * np.cos(CONE) + direction * np.pi / duration
        angle = np.hypot(sideways, upwards) * duration
        turn = np.array([[upwards, sideways], [sideways, -upwards]]) * duration / angle
        final.append(np.cos(angle) * spin + 1j * np.sin(angle) * turn @ spin)
    return np.vdot(*final).real, np.mean(abs(np.array(final) @ spin) ** 2)


if __name__ == "__main__":
    print("B T/2pi   along the field   exact     interference   exact")
    for turns in (0.5, 2, 8, 20):
        duration = 2 * np.pi * turns / FIELD
        (signal, along), (exact_signal, exact_along) = one_turn(duration), exact(duration)
        print(f"{turns:5.1f}       {along:.4f}          {exact_along:.4f}    "
              f"{signal:7.4f}       {exact_signal:7.4f}")
    print(f"Berry phase, for a very slow turn            {np.cos(2 * np.pi * (1 - np.cos(CONE))):7.4f}")

# %% Check
# In the frame that turns with the field the Hamiltonian is constant, and the evolution is a single rotation. This gives the exact columns for every duration, without time steps
# and without a pointer.
#
# The last line is the limit of a slow turn. The time $T$ has dropped out of it, and only the cone remains. The phase from the energy grows with $T$ and is larger than 60 for the slowest turn
# in the table, so a small difference between the two directions would already change the signal.

# %% Change: Wider cone
# For a field in the plane perpendicular to the axis the solid angle is that of a half sphere. The Berry phase is then $\pi$, and the two directions interfere as
# if the field had not turned.
# - FIELD, CONE = 1.0, np.pi / 4
# + FIELD, CONE = 1.0, np.pi / 2

# %% Change: Stronger field
# The theorem asks for a turn that is slow compared with the precession in the field. In a field that is four times stronger the same durations are four times slower.
# - FIELD, CONE = 1.0, np.pi / 4
# + FIELD, CONE = 4.0, np.pi / 4
# -         duration = 2 * np.pi * turns / FIELD
# +         duration = 2 * np.pi * turns
# -     print("B T/2pi   along the field   exact     interference   exact")
# +     print("  T/2pi   along the field   exact     interference   exact")
# -     for turns in (0.5, 2, 8, 20):
# +     for turns in (0.5, 2, 8):

# %% Test
for duration in (1.0, 6.0, 40.0):
    assert np.allclose(one_turn(duration), exact(duration), atol=2e-3)
assert abs(exact(2000.0)[0] - np.cos(2 * np.pi * (1 - np.cos(CONE)))) < 0.01
