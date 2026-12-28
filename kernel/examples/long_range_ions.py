"""Chain of 17 trapped ions whose spins interact over any distance with strength 1 / distance ** power,
and the correlations that spread along it."""
import itertools

import pathtube as pt


def correlation(distance, power, duration, time_step=None, ions=17, field=1.0):
    """Between the ion in the middle and another one. All spins start along the field, where nothing is correlated."""
    qubits, middle = pt.Qubits(ions), ions // 2
    interaction = -sum(qubits.pauli_z[i] * qubits.pauli_z[j] / (j - i) ** power for i, j in itertools.combinations(range(ions), 2))
    return pt.expectation(
        observable=qubits.pauli_z[middle] * qubits.pauli_z[middle + distance],
        initial_state=qubits.product_state([[1, 1]] * ions),
        evolution=pt.time_evolution(interaction - field * sum(qubits.pauli_x), duration, time_step),
    )


if __name__ == "__main__":
    print("correlation at t = 0.5 with the ion at distance 1, 2, 4 and 8")
    for power in (1, 3, 6):
        results = [correlation(distance, power, duration=0.5).compute(target_error=0.001) for distance in (1, 2, 4, 8)]
        print(f"1 / r^{power}:  " + "   ".join(f"{result.value:.4f}" for result in results), f"   ({results[0].method()})")
