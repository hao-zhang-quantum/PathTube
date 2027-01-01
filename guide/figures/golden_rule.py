"""Decay of the level for several couplings with the golden rule, and the energies of the modes after the decay with the Lorentzian."""
import os
from multiprocessing import get_context

import numpy as np

from common import example, rounded, write

COUPLINGS, DURATION, STEPS, EVERY = (0.08, 0.1, 0.125, 0.15), 28.0, 560, 14
FINE, LINE = np.linspace(0, DURATION, 281), np.linspace(-2, 2, 401)

program = example("golden_rule")
pt, x, y, modes, excited, energies = (program[name] for name in ("pt", "x", "y", "MODES", "excited", "energies"))
unit_coupling = sum(x[0] * x[k + 1] + y[0] * y[k + 1] for k in range(modes)) / 2
inside = [k for k in range(modes) if abs(energies[k]) < 2.01]


def series(coupling, site):
    hamiltonian = sum(energies[k] * excited[k + 1] for k in range(modes)) + coupling * unit_coupling
    evolution = pt.time_evolution(hamiltonian, DURATION, time_step=DURATION / STEPS)
    found = pt.expectation(excited[site], program["start"], evolution).time_series(target_error=3e-3)
    return found.values, found.estimated_errors.max()


with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    results = pool.starmap(series, [(coupling, site) for coupling in COUPLINGS for site in (0, *(k + 1 for k in inside))], chunksize=1)
many, decays, lines, rates = len(inside) + 1, [], [], [2 * np.pi * coupling ** 2 / program["SPACING"] for coupling in COUPLINGS]
for number in range(len(COUPLINGS)):
    decays.append(results[number * many][0][::EVERY])
    lines.append([values[-1] for values, _ in results[number * many + 1:(number + 1) * many]])
time = {"label": "time", "low": 0, "high": DURATION, "ticks": [0, 5, 10, 15, 20, 25]}
write("golden_rule", {
    "control": "Coupling", "labels": [f"$g = {coupling:g}$" for coupling in COUPLINGS], "start": 1, "error": max(error for _, error in results),
    "panels": [
        {"kind": "curve", "x": time, "y": {"label": "probability of the level", "low": 0, "high": 1.02, "ticks": [0, 0.2, 0.4, 0.6, 0.8, 1]},
         "series": [{"name": "golden rule", "role": "exact", "x": rounded(FINE), "frames": [rounded(np.exp(-rate * FINE)) for rate in rates]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(np.linspace(0, DURATION, STEPS // EVERY + 1)), "frames": [rounded(one) for one in decays]}]},
        {"kind": "curve", "x": {"label": "energy of the mode", "low": -2.1, "high": 2.1, "ticks": [-2, -1, 0, 1, 2]},
         "y": {"label": "probability of the mode", "low": 0, "high": 0.7, "ticks": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]},
         "series": [{"name": "Lorentzian", "role": "exact", "x": rounded(LINE), "frames": [rounded(coupling ** 2 / (LINE ** 2 + rate ** 2 / 4)) for coupling, rate in zip(COUPLINGS, rates)]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(energies[inside]), "frames": [rounded(one) for one in lines]}]}]})
