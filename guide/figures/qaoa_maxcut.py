"""Fraction of cut edges after one layer for all angles, and the formula for the angle beta on the slider."""
import numpy as np

from common import example, grid, rounded, write

GAMMAS, BETAS = np.linspace(0, np.pi, 41), np.linspace(0, np.pi / 2, 21)
FINE = np.linspace(0, np.pi, 201)

program = example("qaoa_maxcut")
results = [[program["fraction"]([gamma], [beta]).compute() for gamma in GAMMAS] for beta in BETAS]
values = np.array([[result.value for result in row] for row in results])
formula = lambda gamma, beta: 0.5 + 0.5 * np.sin(4 * beta) * np.sin(gamma) * np.cos(gamma) ** 2
print("largest deviation", abs(values - formula(GAMMAS, BETAS[:, None])).max(), "largest value", values.max(), flush=True)

gamma = {"label": "angle $\\gamma$", "low": 0, "high": np.pi, "ticks": [0, 0.5, 1, 1.5, 2, 2.5, 3]}
write("qaoa_maxcut", {
    "control": "Second angle", "labels": [f"$\\beta = {beta:.2f}$" for beta in BETAS], "start": 5, "error": max(result.estimated_error for row in results for result in row),
    "panels": [
        {"kind": "map", "x": {**gamma, "first": 0, "step": GAMMAS[1], "count": len(GAMMAS)},
         "y": {"label": "angle $\\beta$", "first": 0, "step": BETAS[1], "count": len(BETAS), "ticks": [0, 0.4, 0.8, 1.2]},
         "value": {"label": "fraction of cut edges", "scale": "sequential", "limit": 1, "root": False, "ticks": [0, 0.25, 0.5, 0.75, 1]},
         "position": rounded(BETAS), "frames": [grid(values)] * len(BETAS)},
        {"kind": "curve", "x": gamma, "y": {"label": "fraction of cut edges", "low": 0.25, "high": 0.75, "ticks": [0.3, 0.4, 0.5, 0.6, 0.7]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(formula(FINE, beta)) for beta in BETAS]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(GAMMAS), "frames": [rounded(row) for row in values]}]}]})
