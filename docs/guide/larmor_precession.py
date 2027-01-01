# /// script
# dependencies = ["pathtube"]
# ///
"""A spin that points at an angle to a magnetic field does not align with it. It turns around the direction of the field at the Larmor frequency, and its
component along the field stays the same. This program computes all three
components and compares them with the motion of a classical magnetic moment."""
import numpy as np
import pathtube as pt

FIELD = np.array([0.0, 0.0, 1.0])
ANGLE = np.pi / 3
PERIOD = 2 * np.pi / np.linalg.norm(FIELD)

qubits = pt.Qubits(1)
spin = [pauli[0] / 2 for pauli in (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z)]
start = qubits.product_state([[np.cos(ANGLE / 2), np.sin(ANGLE / 2)]])


def components(time):
    """The expectation values of the three components of the spin."""
    hamiltonian = -sum(FIELD[axis] * spin[axis] for axis in range(3))
    evolution = pt.time_evolution(hamiltonian, time)
    return [pt.expectation(spin[axis], start, evolution).compute().value for axis in range(3)]


def exact(time):
    """A classical vector that turns around the field, clockwise as seen from its tip."""
    vector = np.array([np.sin(ANGLE), 0, np.cos(ANGLE)]) / 2
    axis, angle = FIELD / np.linalg.norm(FIELD), -np.linalg.norm(FIELD) * time
    along = axis * (axis @ vector)
    return along + np.cos(angle) * (vector - along) + np.sin(angle) * np.cross(axis, vector)


if __name__ == "__main__":
    print("time     S_x     S_y     S_z       exact")
    for fraction in (0.0, 0.125, 0.25, 0.5, 1.0):
        values = [*components(fraction * PERIOD), *exact(fraction * PERIOD)]
        print(f"{fraction:.3f} T" + "{:7.3f} {:7.3f} {:7.3f}   {:7.3f} {:7.3f} {:7.3f}".format(
            *np.round(values, 6) + 0.0))
