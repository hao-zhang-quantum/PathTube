"""Probability that the spin is still in |0> during the pulse, for several numbers of measurements, and the same at the end with the formula."""
import numpy as np

from common import example, rounded, write

SHOWN, FINE = (1, 2, 4, 8, 16, 32), np.linspace(0, 1, 385)

program = example("zeno_effect")
pt, largest_error = program["pt"], 0.0


def during(measurements, parts):
    """After the given number of parts of the pulse and the measurements that follow them."""
    global largest_error
    qubits = pt.Qubits(1 + measurements)
    gates = [gate for pointer in range(1, 1 + parts) for gate in (pt.gates.rotation_x(0, np.pi / measurements), pt.gates.controlled_not(0, pointer))]
    if not gates:
        return 1.0
    result = pt.expectation((1 + qubits.pauli_z[0]) / 2, qubits.all_zeros(), pt.Circuit(gates, number_of_qubits=1 + measurements)).compute(target_error=2e-3)
    largest_error = max(largest_error, result.estimated_error)
    return result.value


def formula(measurements, share):
    """During the pulse, of which this share is over."""
    parts = min(int(share * measurements + 1e-9), measurements)
    return (1 + np.cos(np.pi / measurements) ** parts * np.cos(np.pi * share - parts * np.pi / measurements)) / 2


final = [program["unchanged"](number) for number in range(1, 33)]
largest_error = max(result.estimated_error for result in final)
points = [[during(number, parts) for parts in range(number + 1)] for number in SHOWN]
on_the_grid = [[dict(zip(range(0, 33, 32 // number), one)).get(place) for place in range(33)] for number, one in zip(SHOWN, points)]
print("largest deviation", max(abs(one.value - program["exact"](number)) for number, one in enumerate(final, 1)))
write("zeno_effect", {
    "control": "Measurements", "labels": [f"$n = {number}$" for number in SHOWN], "start": 3, "error": largest_error,
    "panels": [
        {"kind": "curve", "x": {"label": "part of the pulse that is over", "low": 0, "high": 1, "ticks": [0, 0.25, 0.5, 0.75, 1]},
         "y": {"label": "probability of $|0\\rangle$", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(formula(number, share) for share in FINE) for number in SHOWN]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.arange(33) / 32),
                     "frames": [[None if value is None else round(float(value), 6) for value in one] for one in on_the_grid]}]},
        {"kind": "curve", "x": {"label": "number of measurements $n$", "low": 0, "high": 33, "ticks": [0, 8, 16, 24, 32]},
         "y": {"label": "probability of $|0\\rangle$ at the end", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]}, "position": list(SHOWN),
         "series": [{"name": "exact", "role": "exact", "x": list(range(1, 33)), "values": rounded(program["exact"](number) for number in range(1, 33))},
                    {"name": "PathTube", "role": "pathtube", "x": list(range(1, 33)), "values": rounded(result.value for result in final)}]}]})
