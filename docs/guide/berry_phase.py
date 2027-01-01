# /// script
# dependencies = ["pathtube"]
# ///
"""A magnetic field turns once around a cone and is back at its first direction. If it turns slowly, the spin follows it, which is the adiabatic theorem.
The state then has an additional phase that depends only on the cone, and a second spin makes this phase visible."""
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
