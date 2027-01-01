"""Probability on every site of the ring for several fluxes, and the probability opposite the start against the flux with the formula."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, grid, rounded, write

FLUXES, MANY, FINE, DURATION, STEPS, EVERY = (0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0), np.linspace(0, 1, 17), np.linspace(0, 1, 101), 20.0, 400, 4

program = example("aharonov_bohm_ring")
pt, z, sites, TIMES = program["pt"], program["z"], program["SITES"], np.linspace(0, DURATION, STEPS + 1)


def one_site(flux, site):
    evolution = pt.time_evolution(program["hamiltonian"](flux), DURATION, time_step=DURATION / STEPS)
    series = pt.expectation((1 - z[site]) / 2, program["one_electron"], evolution).time_series(target_error=5e-3)
    return np.clip(series.values[::EVERY], 0, 1), series.estimated_errors.max()


def opposite(flux):
    result = program["probability"](flux)
    return result.value, result.estimated_error


with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    results = pool.starmap(one_site, [(flux, site) for flux in FLUXES for site in range(sites)], chunksize=1)
    points = np.array(pool.map(opposite, MANY, chunksize=1))
maps = [grid([values for values, _ in results[number * sites:(number + 1) * sites]]) for number in range(len(FLUXES))]
exact = [program["exact"](flux) for flux in FINE]
print("largest deviation", max(abs(value - program["exact"](flux)) for value, flux in zip(points[:, 0], MANY)))
flux = {"label": "flux $\\Phi/\\Phi_0$", "low": 0, "high": 1, "ticks": [0, 0.25, 0.5, 0.75, 1]}
write("aharonov_bohm_ring", {
    "control": "Flux", "labels": [f"$\\Phi = {one:g}\\,\\Phi_0$" for one in FLUXES], "start": 4, "error": max(max(error for _, error in results), points[:, 1].max()),
    "panels": [
        {"kind": "map", "x": {"label": "time $Jt$", "first": 0, "step": DURATION / STEPS * EVERY, "count": STEPS // EVERY + 1, "ticks": [0, 5, 10, 15, 20]},
         "y": {"label": "site", "first": 0, "step": 1, "count": sites, "ticks": [0, 10, 20, 30]},
         "value": {"label": "probability", "scale": "sequential", "limit": 1, "root": True, "ticks": [0, 0.05, 0.2, 0.5, 1]}, "frames": maps},
        {"kind": "curve", "x": flux, "y": {"label": "probability opposite the start", "low": 0, "high": 0.25, "ticks": [0, 0.05, 0.1, 0.15, 0.2, 0.25]}, "position": list(FLUXES),
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "values": rounded(exact)},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(MANY), "values": rounded(points[:, 0])}]}]})
