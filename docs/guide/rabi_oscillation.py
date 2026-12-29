# /// script
# dependencies = ["pathtube"]
# ///
"""A spin in a magnetic field precesses about the field at a fixed frequency. A second, weak field that rotates with the spin can turn it over, however
weak it is. This is how magnetic resonance and most single-qubit gates work. This program computes the probability that the spin is flipped, on resonance
and next to it."""
import numpy as np
import pathtube as pt

PRECESSION, STRENGTH = 1.0, 0.2               # ω0 and Ω
PULSE = np.pi / STRENGTH                      # the time of a complete flip on resonance

qubits = pt.Qubits(1)
x, y, z = qubits.pauli_x[0], qubits.pauli_y[0], qubits.pauli_z[0]


def flipped(frequency, time):
    """The probability that the spin points down."""
    def hamiltonian(t):
        drive = np.cos(frequency * t) * x + np.sin(frequency * t) * y
        return PRECESSION / 2 * z + STRENGTH / 2 * drive

    evolution = pt.time_evolution(hamiltonian, time, time_step=0.02)
    return pt.expectation((1 - z) / 2, qubits.all_zeros(), evolution).compute(target_error=1e-3)


def exact(frequency, time):
    """Rabi's formula."""
    rate = np.hypot(STRENGTH, frequency - PRECESSION)
    return (STRENGTH / rate * np.sin(rate * time / 2)) ** 2


if __name__ == "__main__":
    print("frequency   time          PathTube   estimated error   exact")
    for frequency in (1.0, 0.9, 0.6):
        for fraction in (0.5, 1.0):
            result = flipped(frequency, fraction * PULSE)
            print(f"{frequency:.1f} ω0      {fraction:.1f} π/Ω       {result.value:.5f}    "
                  f"{result.estimated_error:.0e}"
                  f"             {exact(frequency, fraction * PULSE):.5f}")
