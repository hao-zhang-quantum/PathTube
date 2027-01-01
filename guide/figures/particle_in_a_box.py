"""Probability density during one revival time for three initial states, and the average position with the exact curve."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, grid, rounded, write

program = example("particle_in_a_box")
pt, position, sites, steps, revival = (program[name] for name in ("pt", "position", "SITES", "STEPS", "REVIVAL"))
STARTS = {"wave packet": program["wave"], "two lowest states": np.sin(np.pi * position) + np.sin(2 * np.pi * position),
          "ground state of the left half": np.where(position < 0.5, np.sin(2 * np.pi * position), 0) + 1e-9}
EVERY, POINTS, FINE = 8, 40, np.linspace(0, 1, 401)


def density(start, site):
    evolution = program["prepare"](STARTS[start]).then(pt.time_evolution(program["hamiltonian"], revival, time_step=revival / steps, order=4))
    series = pt.expectation(program["occupation"][site], program["first_site"], evolution).time_series(target_error=0.03)
    return series.values[-steps - 1:], series.estimated_errors.max()


with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    results = pool.starmap(density, [(start, site) for start in STARTS for site in range(sites)], chunksize=1)
maps, averages, exact = [], [], []
for number, start in enumerate(STARTS):
    probabilities = np.array([values for values, _ in results[number * sites:(number + 1) * sites]])
    maps.append(probabilities[:, ::EVERY] / program["SPACING"])
    averages.append(position @ probabilities)
    program["wave"] = STARTS[start]
    exact.append([program["exact"](time * revival) for time in FINE])
    print(start, "largest density", maps[-1].max(), "largest deviation", max(abs(averages[-1][::2] - exact[-1])), flush=True)
limit = np.ceil(max(one.max() for one in maps))
time = {"label": "time $t/T$", "low": 0, "high": 1, "ticks": [0, 0.25, 0.5, 0.75, 1]}
write("particle_in_a_box", {
    "control": "Start", "labels": list(STARTS), "start": 0, "error": max(error for _, error in results),
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": EVERY / steps, "count": steps // EVERY + 1},
         "y": {"label": "position $x$", "first": position[0], "step": program["SPACING"], "count": sites, "ticks": [0.1, 0.3, 0.5, 0.7, 0.9]},
         "value": {"label": "probability density", "scale": "sequential", "limit": limit, "root": False, "ticks": list(range(int(limit) + 1))}, "frames": [grid(one, limit) for one in maps]},
        {"kind": "curve", "x": time, "y": {"label": "average position", "low": 0.1, "high": 0.9, "ticks": [0.1, 0.3, 0.5, 0.7, 0.9]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(one) for one in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.linspace(0, 1, POINTS + 1)), "frames": [rounded(one[::steps // POINTS]) for one in averages]}]}]})
