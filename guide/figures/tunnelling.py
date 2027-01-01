"""Probability density of the packet for several heights of the barrier, and the probability of passing it with the formula."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, grid, rounded, write

RATIOS, HEIGHTS, FINE, STEPS, EVERY = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0), np.linspace(0, 3, 13), np.linspace(0, 3, 121), 200, 2

program = example("tunnelling")
pt, position, sites, duration, energy = (program[name] for name in ("pt", "position", "SITES", "DURATION", "ENERGY"))


def density(ratio, site):
    evolution = program["packet"].then(pt.time_evolution(program["kinetic"] + ratio * energy * program["in_barrier"], duration, time_step=duration / STEPS))
    series = pt.expectation(program["occupation"][site], program["first_site"], evolution).time_series(target_error=0.03)
    return series.values[-STEPS - 1::EVERY] / program["SPACING"], series.estimated_errors.max()


def passing(ratio):
    return program["transmitted"](ratio * energy)


with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    passed = pool.map_async(passing, HEIGHTS, chunksize=1)
    results = pool.starmap(density, [(ratio, site) for ratio in RATIOS for site in range(sites)], chunksize=1)
    passed = np.array(passed.get())
maps = [np.array([values for values, _ in results[number * sites:(number + 1) * sites]]) for number in range(len(RATIOS))]
exact = [program["exact"](ratio * energy) for ratio in FINE]
print("largest density", max(one.max() for one in maps), "largest deviation", max(abs(passed - exact[::10])))
limit = np.ceil(20 * max(one.max() for one in maps)) / 20
ratio = {"label": "height of the barrier $V/E$", "low": 0, "high": 3, "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3]}
write("tunnelling", {
    "control": "Height", "labels": [f"$V = {ratio:g}\\,E$" for ratio in RATIOS], "start": 3, "error": max(error for _, error in results),
    "panels": [
        {"kind": "map", "x": {"label": "time", "first": 0, "step": duration / STEPS * EVERY, "count": STEPS // EVERY + 1, "ticks": [0, 2, 4, 6, 8, 10]},
         "y": {"label": "position $x$", "first": position[0], "step": program["SPACING"], "count": sites, "ticks": [-10, -5, 0, 5, 10]},
         "value": {"label": "probability density", "scale": "sequential", "limit": limit, "root": True, "ticks": [0, 0.02, 0.1, 0.2, 0.3]}, "frames": [grid(one, limit) for one in maps]},
        {"kind": "curve", "x": ratio, "y": {"label": "probability of passing", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]}, "position": list(RATIOS),
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "values": rounded(exact)},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(HEIGHTS), "values": rounded(passed)}]}]})
