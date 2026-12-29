# /// script
# dependencies = ["pathtube"]
# ///
"""In 2023 a processor with 127 qubits measured the magnetization of a kicked Ising model that was too large for a complete state vector. The
measurement started a contest with classical methods, and the circuit has become a standard test for them. This program computes the expectation
value of Z on qubit 62 in the middle of the processor after five to eight steps."""
import numpy as np
import pathtube as pt

QUBITS, MEASURED = 127, 62

# (steps, angle in units of π/32) -> <Z_62>, from R. dos Reis, arXiv:2612.39638 (2026)
PUBLISHED = {(5, 8): 0.519411, (6, 8): 0.489997, (7, 8): 0.469863, (8, 8): 0.471348}


def eagle():
    """The pairs of neighbours, numbered as on the processor."""
    bonds, lines, first = [], [], 0
    for line in range(7):
        places = range(14) if line == 0 else range(1, 15) if line == 6 else range(15)
        lines.append({place: first + index for index, place in enumerate(places)})
        bonds += [(lines[line][place], lines[line][place + 1]) for place in places[:-1]]
        first += len(places) + 4                          # four joining qubits follow each line
    for line in range(6):
        for index, place in enumerate(range(line % 2 * 2, 15, 4)):
            joining = max(lines[line].values()) + 1 + index
            bonds += [(lines[line][place], joining), (joining, lines[line + 1][place])]
    return bonds


def magnetization(steps, angle):
    kicks = [pt.gates.rotation_x(qubit, angle) for qubit in range(QUBITS)]
    couplings = [pt.gates.rotation_zz(i, j, -np.pi / 2) for i, j in eagle()]
    circuit = pt.Circuit(steps * (kicks + couplings))
    qubits = pt.Qubits(QUBITS)
    return pt.expectation(qubits.pauli_z[MEASURED], qubits.all_zeros(), circuit)


if __name__ == "__main__":
    print("steps   angle      qubits that matter   PathTube   estimated error   published")
    for (steps, angle), published in PUBLISHED.items():
        problem = magnetization(steps, angle * np.pi / 32)
        needed = problem.simulation_plan().active_qubits
        result = problem.compute(target_error=0.01)
        print(f"{steps}       {angle:2d} π/32   {needed:<20} "
              f"{result.value:.6f}   {result.estimated_error:<17.4f} {published:.6f}")
