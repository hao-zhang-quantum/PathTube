"""Quench of the transverse-field Ising model on a 6 x 6 lattice: all spins point up, and at time 0 the field is switched on."""
import pathtube as pt


def magnetization(row, column, field, duration, time_step=None):
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    interaction = -sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds)
    hamiltonian = interaction - field * sum(qubits.pauli_x)
    return pt.expectation(
        observable=qubits.pauli_z[row, column],
        initial_state=qubits.all_zeros(),
        evolution=pt.time_evolution(hamiltonian, duration, time_step),
    )


if __name__ == "__main__":
    print("one value:", magnetization(2, 2, field=1.0, duration=0.5).compute(target_error=0.01))

    print("\nthe whole curve, for a strong field")
    series = magnetization(2, 2, field=3.0, duration=0.6).time_series(target_error=0.02)
    for time, value, error in list(zip(series.times, series.values, series.estimated_errors))[::4]:
        print(f"t = {time:.2f}   {value:+.4f} +- {error:.4f}")
