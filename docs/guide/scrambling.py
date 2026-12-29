# /// script
# dependencies = ["pathtube"]
# ///
"""If one qubit of a large circuit is disturbed, the disturbance spreads until no single qubit shows it any more. This is called scrambling and also
describes how black holes hide information. An experiment on a superconducting processor followed it in 2021 with an echo: run a random circuit, flip one qubit, run the
circuit backwards, and look at another qubit. This program follows the same echo on 16 qubits."""
import numpy as np
import pathtube as pt

SIDE, MEASURED, FLIPPED = 4, 5, 10
CIRCUITS = 40

lattice = pt.SquareLattice(SIDE, SIDE)
qubits = pt.Qubits(lattice)
AXES = [(1, 0), (0, 1), (np.sqrt(0.5), np.sqrt(0.5)), (np.sqrt(0.5), -np.sqrt(0.5))]
ISWAP = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]])


def random_gates(cycles, seed):
    """The circuit as a list of matrices and the qubits that they act on."""
    generator, gates, last = np.random.default_rng(seed), [], np.full(len(lattice), -1)
    for cycle in range(cycles):
        # Never the same root twice in a row on a qubit
        last = ((last + generator.integers(1, 4, len(lattice))) % 4 if cycle
                else generator.integers(4, size=len(lattice)))
        for qubit, choice in enumerate(last):
            a, b = AXES[choice]
            gates.append((np.array([[1, -1j * a - b], [-1j * a + b, 1]]) / np.sqrt(2), (qubit,)))
        for i, j in lattice.bonds:
            row, column = lattice.position(i)
            place = column if j == i + 1 else row
            if (j == i + 1) == (cycle % 2 == 0) and place % 2 == cycle // 2 % 2:
                gates.append((ISWAP, (i, j)))
    return gates


def correlator(cycles, seed):
    circuit = pt.Circuit([pt.gates.unitary(matrix, *places)
                          for matrix, places in random_gates(cycles, seed)])
    return pt.otoc(circuit, butterfly_operator=qubits.pauli_x[FLIPPED],
                   measured_operator=qubits.pauli_z[MEASURED], initial_state=qubits.all_zeros())


def exact(cycles, seed):
    """The same with a complete state vector in NumPy."""
    def apply(state, matrix, places):
        size = len(places)
        state = np.tensordot(matrix.reshape((2,) * 2 * size), state, (range(size, 2 * size), places))
        return np.moveaxis(state, range(size), places)

    state = np.zeros((2,) * len(lattice), complex)
    state[(0,) * len(lattice)] = 1
    gates = random_gates(cycles, seed)
    for matrix, places in gates:
        state = apply(state, matrix, places)
    state = np.flip(state, FLIPPED)
    for matrix, places in reversed(gates):
        state = apply(state, matrix.conj().T, places)
    up, down = np.moveaxis(np.abs(state) ** 2, MEASURED, 0)
    return up.sum() - down.sum()


if __name__ == "__main__":
    print(f"cycles   average over {CIRCUITS} circuits   first circuit   exact")
    for cycles in (2, 4, 6, 8, 12):
        values = [correlator(cycles, seed).compute().value for seed in range(CIRCUITS)]
        first, reference = round(values[0], 6) + 0.0, round(exact(cycles, 0), 6) + 0.0
        print(f"{cycles:2d}       {np.mean(values):+.4f}                    {first:+.6f}"
              f"       {reference:+.6f}")
