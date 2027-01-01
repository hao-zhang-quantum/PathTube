"""Probability density for several heights of the barrier, and the probability of finding the particle on the left with the exact curve."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, grid, rounded, write

BARRIERS, DURATION, STEPS, EVERY, POINTS = (1.5, 2.0, 2.5), 50.0, 1200, 10, 40

program = example("double_well")
pt, position, sites, middle = program["pt"], program["position"], program["SITES"], program["SITES"] // 2
shape = (position ** 2 / program["DISTANCE"] ** 2 - 1) ** 2
kinetic_matrix = program["matrix"] - np.diag(program["energies"])


def density(barrier, site):
    potential = sum(barrier * shape[i] * program["occupation"][i] for i in range(sites))
    evolution = program["prepare"](program["wave"]).then(pt.time_evolution(program["kinetic"] + potential, DURATION, time_step=DURATION / STEPS, order=4))
    series = pt.expectation(program["occupation"][site], program["first_site"], evolution).time_series(target_error=0.03)
    return series.values[-STEPS - 1:], series.estimated_errors.max()


with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    results = pool.starmap(density, [(barrier, site) for barrier in BARRIERS for site in range(sites)], chunksize=1)
maps, points, exact, fine = [], [], [], np.linspace(0, DURATION, 401)
for number, barrier in enumerate(BARRIERS):
    probabilities = np.array([values for values, _ in results[number * sites:(number + 1) * sites]])
    maps.append(probabilities[:, ::EVERY] / program["SPACING"])
    points.append((probabilities[:middle].sum(axis=0) + probabilities[middle] / 2)[::STEPS // POINTS])
    program["levels"], program["waves"] = np.linalg.eigh(kinetic_matrix + np.diag(barrier * shape))
    exact.append([program["exact"](time) for time in fine])
    print(barrier, "period", 2 * np.pi / np.diff(program["levels"])[0], "largest density", maps[-1].max(), "largest deviation", max(abs(points[-1] - exact[-1][::10])), flush=True)
limit = np.ceil(10 * max(one.max() for one in maps)) / 10
time = {"label": "time", "low": 0, "high": DURATION, "ticks": [0, 10, 20, 30, 40, 50]}
write("double_well", {
    "control": "Barrier", "labels": [f"$V = {barrier:g}$" for barrier in BARRIERS], "start": 1, "error": max(error for _, error in results),
    "panels": [
        {"kind": "map", "x": {**time, "first": 0, "step": DURATION / STEPS * EVERY, "count": STEPS // EVERY + 1},
         "y": {"label": "position $x$", "first": position[0], "step": program["SPACING"], "count": sites, "ticks": [-4, -2, 0, 2, 4]},
         "value": {"label": "probability density", "scale": "sequential", "limit": limit, "root": False, "ticks": [0, 0.2, 0.4, 0.6, 0.8]}, "frames": [grid(one, limit) for one in maps]},
        {"kind": "curve", "x": time, "y": {"label": "probability on the left", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(fine), "frames": [rounded(one) for one in exact]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.linspace(0, DURATION, POINTS + 1)), "frames": [rounded(one) for one in points]}]}]})
