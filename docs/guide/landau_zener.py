# /// script
# dependencies = ["pathtube"]
# ///
"""Two energy levels approach each other, avoid a crossing by a gap, and separate again. Whether a system follows the lower level or jumps to the upper one
depends on how fast it is driven through. The same competition decides about chemical reactions, molecules made from cold atoms, and quantum annealers.
This program sweeps a two-level system through the crossing and computes the probability that it ends up in the excited state."""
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
