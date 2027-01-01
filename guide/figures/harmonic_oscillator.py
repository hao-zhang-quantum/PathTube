"""Probability density during two periods for several widths at the start, and the width with the exact curve."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, grid, rounded, write

WIDTHS, PERIODS, EVERY, POINTS = (0.45, 0.55, np.sqrt(0.5), 0.85, 1.0), 2, 4, 40

program = example("harmonic_oscillator")
pt, position, sites, steps = program["pt"], program["position"], program["SITES"], PERIODS * program["STEPS"]
duration = PERIODS * program["PERIOD"]
FINE = np.linspace(0, duration, 241)


def series(width, observable):
    packet = program["prepare"](np.exp(-(position - program["START"]) ** 2 / (4 * width ** 2)))
    evolution = packet.then(pt.time_evolution(program["kinetic"] + program["potential"], duration, time_step=duration / steps, order=4))
    found = pt.expectation(observable, program["first_site"], evolution).time_series(target_error=0.03)
    return found.values[-steps - 1:], found.estimated_errors.max()


moments = [sum(position[site] ** power * program["occupation"][site] for site in range(sites)) for power in (1, 2)]
with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    results = pool.starmap(series, [(width, observable) for width in WIDTHS for observable in (*moments, *program["occupation"])], chunksize=1)
maps, points, exact = [], [], []
for number, width in enumerate(WIDTHS):
    center, square, *probabilities = np.array([values for values, _ in results[number * (sites + 2):(number + 1) * (sites + 2)]])
    maps.append(np.array(probabilities)[:, ::EVERY] / program["SPACING"])
    points.append(np.sqrt(square - center ** 2)[::steps // POINTS])
    program["WIDTH"] = width
    exact.append(program["exact"](FINE)[1])
    print(width, "largest density", maps[-1].max(), "largest deviation", max(abs(points[-1] - program["exact"](np.linspace(0, duration, POINTS + 1))[1])), flush=True)
limit = np.ceil(10 * max(one.max() for one in maps)) / 10
time = {"label": "time", "low": 0, "high": duration, "ticks": [0, 2, 4, 6, 8, 10, 12]}
write("harmonic_oscillator", {
    "control": "Width", "labels": [f"$\\sigma = {width:.2f}$" for width in WIDTHS], "start": 2, "error": max(error for _, error in results),
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": duration / steps * EVERY, "count": steps // EVERY + 1},
         "y": {"label": "position $x$", "first": position[0], "step": program["SPACING"], "count": sites, "ticks": [-4, -2, 0, 2, 4]},
         "value": {"label": "probability density", "scale": "sequential", "limit": limit, "root": False, "ticks": [0, 0.2, 0.4, 0.6, 0.8]}, "frames": [grid(one, limit) for one in maps]},
        {"kind": "curve", "x": time, "y": {"label": "width of the packet", "low": 0, "high": 1.25, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1, 1.2]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(one) for one in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.linspace(0, duration, POINTS + 1)), "frames": [rounded(one) for one in points]}]}]})
