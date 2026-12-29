# /// script
# dependencies = ["pathtube"]
# ///
"""Spins that precess in slightly different fields soon point in all directions, and their common signal is gone. It can be recovered: after a pulse that turns
every spin by half a turn, the fast ones are behind the slow ones, and all of them meet again after the same time. The echo is the basis of magnetic
resonance imaging and of most coherence times that are quoted for qubits. This program computes the signal before, at and after the echo."""
import numpy as np
import pathtube as pt

SPINS, COUPLING, PULSE_TIME = 20, 0.0, 6.0
FREQUENCIES = 1 + 0.5 * np.random.default_rng(2).normal(size=SPINS)

qubits = pt.Qubits(SPINS)
x, z = qubits.pauli_x, qubits.pauli_z

hamiltonian = sum(FREQUENCIES[i] / 2 * z[i] for i in range(SPINS))
hamiltonian += COUPLING / 4 * sum(z[i] * z[i + 1] for i in range(SPINS - 1))
pulse = pt.Circuit([pt.gates.rotation_x(i, np.pi) for i in range(SPINS)])


def signal(time):
    """The average of X over all spins. The pulse is applied if the time has come."""
    evolution = pt.time_evolution(hamiltonian, min(time, PULSE_TIME))
    if time > PULSE_TIME:
        evolution = evolution.then(pulse).then(
            pt.time_evolution(hamiltonian, time - PULSE_TIME))
    along_x = qubits.product_state([[1, 1]] * SPINS)
    return pt.expectation(sum(x) / SPINS, along_x, evolution).compute()


def exact(time):
    """Every spin turns with its own frequency, and its neighbours shrink the signal."""
    turned = time if time <= PULSE_TIME else time - 2 * PULSE_TIME
    neighbours = np.array([1] + [2] * (SPINS - 2) + [1])
    return np.mean(np.cos(FREQUENCIES * turned) * np.cos(COUPLING * time / 2) ** neighbours)


if __name__ == "__main__":
    print("time   PathTube    exact")
    for time in (0.5, 3.0, 6.0, 9.0, 11.5, 12.0, 12.5):
        print(f"{time:4.1f}   {signal(time).value:+.6f}   {exact(time):+.6f}")
