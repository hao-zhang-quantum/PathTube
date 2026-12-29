# /// script
# dependencies = ["pathtube"]
# ///
"""A quantum battery stores energy in many qubits that are charged together. A paper of 2026 charges a ring of 104 qubits by kicks, gives an exact formula for
the energy, and runs the circuit on a quantum processor. This program computes the energy of the same ring after each kick."""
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
