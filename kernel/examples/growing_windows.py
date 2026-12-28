"""Why small windows are enough: the value on a chain of 40 sites, put together from windows, against a single window around the measured spin."""
import warnings

import pathtube as pt


def magnetization(sites, duration, time_step=None):
    """Of a spin in the middle of a Heisenberg chain that starts with alternating spins. The measured one points up at first."""
    qubits, middle = pt.Qubits(pt.Chain(sites)), 2 * (sites // 4)
    paulis = (qubits.pauli_x, qubits.pauli_y, qubits.pauli_z)
    hamiltonian = sum(pauli[i] * pauli[i + 1] for pauli in paulis for i in range(sites - 1)) / 4
    return pt.expectation(qubits.pauli_z[middle], qubits.neel_state(), pt.time_evolution(hamiltonian, duration, time_step))


if __name__ == "__main__":
    warnings.simplefilter("ignore")                   # small windows warn that they do not reach the target
    step = 0.05                                       # the same time step everywhere, so that only the windows make a difference
    accurate = magnetization(40, 2.0, step).compute(target_error=1e-9, method="linked_clusters", largest_window=20).value
    for window in (9, 11, 13):
        alone = magnetization(window + 1, 2.0, step).compute(method="state_vector").value
        combined = magnetization(40, 2.0, step).compute(target_error=1e-9, method="linked_clusters", largest_window=window)
        print(f"one chain of {window + 1:2d} sites is off by {abs(alone - accurate):.1e}, all windows of {window:2d} sites together "
              f"by {abs(combined.value - accurate):.1e} (estimated error {combined.window_error:.1e})")
