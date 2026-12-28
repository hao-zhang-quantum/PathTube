"""Out-of-time-order correlator (OTOC) of a random circuit on a 5 x 5 lattice, which shows how far a disturbance has
spread after a few layers.

The circuit runs forward, the butterfly operator flips one qubit, and the circuit runs backward. The correlator is 1 as long as the measured
qubit does not notice the flip."""
import numpy as np

import pathtube as pt

SIDE = 5


def random_circuit(layers, seed=0):
    """Random rotations of all qubits, then fermionic simulation gates on a quarter of the bonds, in turn."""
    generator, gates = np.random.default_rng(seed), []
    for layer in range(layers):
        gates += [pt.gates.rotation("XYZ"[generator.integers(3)], qubit, np.pi / 2) for qubit in range(SIDE ** 2)]
        step, start = (1 if layer % 2 == 0 else SIDE), layer // 2 % 2
        for site in range(SIDE ** 2):
            row, column = divmod(site, SIDE)
            position = column if step == 1 else row
            if position % 2 == start and position + 1 < SIDE:
                gates.append(pt.gates.fermionic_simulation(site, site + step, 0.25 * np.pi, np.pi / 6))
    return pt.Circuit(gates)


def correlator(butterfly, layers, measured=12):
    qubits = pt.Qubits(pt.SquareLattice(SIDE, SIDE))
    return pt.otoc(random_circuit(layers), butterfly_operator=qubits.pauli_x[butterfly], measured_operator=qubits.pauli_z[measured],
                   initial_state=qubits.all_zeros())


if __name__ == "__main__":
    print("a flip in every qubit of the middle row, the measured qubit being the one in the center")
    for layers in (2, 4, 6):
        problems = [correlator(butterfly, layers) for butterfly in range(10, 15)]
        values = [problem.compute(target_error=0.01).value for problem in problems]
        plan = problems[0].simulation_plan()
        print(f"{layers} layers: " + "  ".join(f"{value:+.3f}" for value in values),
              f"   ({plan.gates_needed} of {plan.gates_given} gates matter for the first)")
