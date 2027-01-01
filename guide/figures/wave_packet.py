"""Probability density of the packet, and the path tubes of detectors at several positions."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, grid, rounded, write

DETECTORS, DURATION, COLUMNS, STEPS = (-2.0, 0.0, 2.0, 4.4, 6.0), 5.0, 51, 100
TIMES = np.linspace(0, DURATION, COLUMNS)

program = example("wave_packet")
pt, position, packet, sites = program["pt"], program["position"], program["packet"], program["SITES"]
evolution = packet.then(pt.time_evolution(program["kinetic"], DURATION, time_step=DURATION / STEPS))


def density(site):
    series = pt.expectation(program["occupation"][site], program["first_site"], evolution).time_series(target_error=0.02)
    return series.values[-STEPS - 1::STEPS // (COLUMNS - 1)] / program["SPACING"], series.estimated_errors.max()


def tube(detector):
    """What every position contributes, as a share of the probability at the detector."""
    site = int(np.argmin(abs(position - detector)))
    fine = packet.then(pt.time_evolution(program["kinetic"], DURATION, time_step=DURATION / STEPS / 2))
    result = pt.expectation(program["occupation"][site], program["first_site"], fine).compute(
        method="path_tube", max_configurations=64, qubits_per_group=1, target_error=0.05)
    columns = []
    for time in TIMES[:-1]:
        kept = result.path_tube(packet.duration + time + 1e-6)
        contributions = kept.contributions + abs(kept.forward_amplitudes) ** 2 / 2           # with the constant of (1 - Z)/2
        columns.append(np.bincount(np.argmax(kept.configurations, axis=1), contributions, sites) / result.value)
    print(position[site], result, "sums", min(map(sum, columns)), max(map(sum, columns)), "largest", np.max(columns), np.min(columns), flush=True)
    return np.array([*columns, np.eye(sites)[site]]).T, result.estimated_error


with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    tubes, rows = pool.map_async(tube, DETECTORS, chunksize=1), pool.map(density, range(sites), chunksize=1)
    tubes = tubes.get()
x = {"label": "time", "first": 0, "step": TIMES[1], "count": COLUMNS, "ticks": [0, 1, 2, 3, 4, 5]}
y = {"label": "position $x$", "first": position[0], "step": program["SPACING"], "count": sites, "ticks": [-10, -5, 0, 5, 10]}
write("wave_packet", {
    "control": "Detector", "labels": [f"$x = {detector:g}$" for detector in DETECTORS], "start": 3, "error": max(error for _, error in (*rows, *tubes)),
    "panels": [
        {"kind": "map", "x": x, "y": y, "position": list(DETECTORS),
         "value": {"label": "probability density", "scale": "sequential", "limit": 0.4, "root": True, "ticks": [0, 0.02, 0.1, 0.2, 0.4]},
         "frames": [grid([values for values, _ in rows], 0.4)] * len(DETECTORS)},
        {"kind": "map", "x": x, "y": y, "lines": [{"x": [0, DURATION], "y": [program["START"], detector]} for detector in DETECTORS],
         "value": {"label": "share of the probability", "scale": "diverging", "limit": 1, "root": True, "ticks": [-1, -0.3, 0, 0.1, 0.3, 1]},
         "frames": [grid(one) for one, _ in tubes]}]})
