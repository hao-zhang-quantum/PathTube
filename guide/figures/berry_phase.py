"""Probability that the spin follows the field, and the interference signal against the angle of the cone, for several durations of the turn."""
import os
from multiprocessing import get_context

import numpy as np

from common import EXAMPLES, Example, example, rounded, write

TURNS, ANGLES, FINE = (0.5, 1, 2, 4, 8, 16), np.arange(5, 91, 5), np.linspace(1, 90, 179)

example("berry_phase")
text = Example(EXAMPLES / "berry_phase.py").program


def at(degrees):
    """The program for this angle of the cone."""
    names = {"__name__": "berry_phase"}
    exec(text.replace("CONE = 1.0, np.pi / 4", f"CONE = 1.0, {np.radians(degrees)!r}"), names)
    return names


def one_turn(turns, degrees):
    return at(degrees)["one_turn"](2 * np.pi * turns)


assert text.count("CONE = 1.0, np.pi / 4") == 1
with get_context("fork").Pool(min(24, os.cpu_count())) as pool:
    results = np.array(pool.starmap(one_turn, [(turns, degrees) for turns in TURNS for degrees in ANGLES.tolist()], chunksize=1)).reshape(len(TURNS), -1, 2)
exact = np.array([[at(float(degrees))["exact"](2 * np.pi * turns) for degrees in FINE] for turns in TURNS])
print("largest deviation", abs(results - exact[:, [int(np.argmin(abs(FINE - one))) for one in ANGLES]]).max())
angle = {"label": "angle of the cone $\\theta$ (degrees)", "low": 0, "high": 90, "ticks": [0, 15, 30, 45, 60, 75, 90]}
write("berry_phase", {
    "control": "Time of the turn", "labels": [f"$T = {2 * np.pi * turns:.1f}/B$" for turns in TURNS], "start": 4, "error": 0.002,
    "panels": [
        {"kind": "curve", "x": angle, "y": {"label": "probability along the field", "low": 0.5, "high": 1.02, "ticks": [0.5, 0.6, 0.7, 0.8, 0.9, 1]},
         "series": [{"name": "exact", "role": "exact", "x": rounded(FINE), "frames": [rounded(one) for one in exact[:, :, 1]]},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(ANGLES), "frames": [rounded(one) for one in results[:, :, 1]]}]},
        {"kind": "curve", "x": angle, "y": {"label": "interference signal", "low": -1.05, "high": 1.05, "ticks": [-1, -0.5, 0, 0.5, 1]},
         "series": [{"name": "Berry phase", "role": "exact", "x": rounded(FINE), "values": rounded(np.cos(2 * np.pi * (1 - np.cos(np.radians(FINE)))))},
                    {"name": "PathTube", "role": "pathtube", "x": rounded(ANGLES), "frames": [rounded(one) for one in results[:, :, 0]]}]}]})
