# /// script
# dependencies = ["pathtube"]
# ///
"""One gate puts a qubit into a superposition of 0 and 1, and a row of controlled-NOT gates copies the bit to all other qubits. In the GHZ state that
results, every single qubit looks random, and still all of them agree. This program builds the state on 20 qubits and measures one qubit, a pair, and all
of them together."""
from math import cos, prod

import pathtube as pt

QUBITS = 20

qubits = pt.Qubits(QUBITS)
x, z = qubits.pauli_x, qubits.pauli_z
all_x = prod(x)                               # X on every qubit

prepare = [pt.gates.hadamard(0)]
prepare += [pt.gates.controlled_not(qubit, qubit + 1) for qubit in range(QUBITS - 1)]


def measure(observable, angle=0.0):
    """In the GHZ state, after every qubit was turned about z by this angle."""
    turns = [pt.gates.rotation_z(qubit, angle) for qubit in range(QUBITS)]
    circuit = pt.Circuit(prepare + turns)
    return pt.expectation(observable, qubits.all_zeros(), circuit).compute().value


def exact(angle):
    """The product of all X."""
    return cos(QUBITS * angle)


if __name__ == "__main__":
    first, last = 0, QUBITS - 1
    print(f"one qubit        <Z>   {measure(z[first]):+.6f}")
    print(f"first and last   <ZZ>  {measure(z[first] * z[last]):+.6f}")
    print(f"first and last   <XX>  {measure(x[first] * x[last]):+.6f}")
    print("angle            <X...X>    exact")
    for angle in (0.0, 0.05, 0.1, 0.15):
        print(f"{angle:.2f}             {measure(all_x, angle):+.6f}   {exact(angle):+.6f}")
