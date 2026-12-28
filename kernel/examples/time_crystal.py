"""Ising magnet on a 6 x 6 lattice that is kicked once per period. The kick should flip all spins but turns them slightly too little.
Without interactions the errors add up. With them the magnetization keeps coming back every second period: a time crystal."""
import numpy as np

import pathtube as pt


def magnetization(row, column, kick_error, coupling, periods):
    qubits = pt.Qubits(pt.SquareLattice(6, 6))
    kick = np.pi * (1 - kick_error) * sum(qubits.pauli_x)                                       # for half a period
    interaction = -2 * coupling * sum(qubits.pauli_z[i] * qubits.pauli_z[j] for i, j in qubits.lattice.bonds)   # for the other half
    period = pt.time_evolution(kick, 0.5).then(pt.time_evolution(interaction, 0.5))
    evolution = period
    for _ in range(periods - 1):
        evolution = evolution.then(period)
    return pt.expectation(qubits.pauli_z[row, column], qubits.all_zeros(), evolution)


if __name__ == "__main__":
    kick_error = 0.1
    for periods in (1, 2, 3, 4):
        result = magnetization(2, 2, kick_error, coupling=0.3, periods=periods).compute(target_error=0.02)
        print(f"after {periods} period{'s' if periods > 1 else ' '}: {result.value:+.3f} +- {result.estimated_error:.3f}   "
              f"without interactions {np.cos(np.pi * (1 - kick_error) * periods):+.3f}")
