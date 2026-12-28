"""The kicked Ising model on 127 qubits that are connected as on IBM's Eagle processor (Kim et al., Nature 618, 500 (2023)): every step turns all
qubits by an angle about x and then lets all neighbours interact. The circuit is written and read as OpenQASM here, as if it came from elsewhere."""
import pathtube as pt


def eagle():
    """The pairs of neighbours: seven lines of qubits, joined by four qubits between every two of them."""
    lines, bonds, first = [], [], 0
    for line in range(7):
        places = range(14) if line == 0 else range(1, 15) if line == 6 else range(15)
        numbers = {place: first + index for index, place in enumerate(places)}
        bonds += [(numbers[place], numbers[place + 1]) for place in places if place + 1 in numbers]
        lines.append(numbers)
        first += len(places) + 4
    for line, (above, below) in enumerate(zip(lines, lines[1:])):
        for index, place in enumerate(range(line % 2 * 2, 15, 4)):
            joining = max(above.values()) + 1 + index
            bonds += [(above[place], joining), (joining, below[place])]
    return bonds


def openqasm(angle, steps):
    step = [f"rx({angle}) q;"] + [f"rzz(-pi/2) q[{i}],q[{j}];" for i, j in eagle()]
    return "\n".join(["OPENQASM 2.0;", 'include "qelib1.inc";', "qreg q[127];"] + steps * step)


def magnetization(angle, steps, qubit=None):
    """The average of Z over all qubits, or Z of one of them."""
    circuit = pt.Circuit.from_openqasm(openqasm(angle, steps))
    qubits = pt.Qubits(circuit.number_of_qubits)
    observable = sum(qubits.pauli_z) / len(qubits) if qubit is None else qubits.pauli_z[qubit]
    return pt.expectation(observable, qubits.all_zeros(), circuit)


if __name__ == "__main__":
    for angle in (0.2, 0.4, 0.8, 1.2):
        print(f"angle {angle}: Z of qubit 62 after 5 steps", magnetization(angle, 5, qubit=62).compute(target_error=0.01))
