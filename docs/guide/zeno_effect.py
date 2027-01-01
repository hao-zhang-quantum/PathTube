# /// script
# dependencies = ["pathtube"]
# ///
"""A pulse turns a spin from $|0\rangle$ to $|1\rangle$. If the spin is measured on the way, it is found in $|0\rangle$ with a high probability and has to start again. This program
computes how the probability of staying in $|0\rangle$ grows with the number of measurements."""
import numpy as np
import pathtube as pt

PULSE = np.pi


def unchanged(measurements):
    """The probability of finding the spin in |0> after the pulse."""
    qubits = pt.Qubits(1 + measurements)                                 # the spin and the pointers
    gates = []
    for pointer in range(1, 1 + measurements):
        gates.append(pt.gates.rotation_x(0, PULSE / measurements))
        gates.append(pt.gates.controlled_not(0, pointer))
    in_zero = (1 + qubits.pauli_z[0]) / 2
    return pt.expectation(in_zero, qubits.all_zeros(), pt.Circuit(gates)).compute(target_error=1e-3)


def exact(measurements):
    return (1 + np.cos(PULSE / measurements) ** measurements) / 2


if __name__ == "__main__":
    print("measurements   still in |0>   estimated error   exact")
    for measurements in (1, 2, 4, 8, 16, 32):
        result = unchanged(measurements)
        print(f"{measurements:7d}        {abs(result.value):.4f}         {result.estimated_error:.0e}             "
              f"{exact(measurements):.4f}")
