"""<Y> at all times from circuits of both orders for several steps, the exact curve, and the errors at t = 2."""
import numpy as np

from common import example, rounded, write

DIVISIONS, END, AT = (2, 3, 4, 6, 8, 12, 16, 24, 32), 4.0, 2.0                # steps in the time 1
FINE = np.linspace(0, END, 161)

program = example("trotter_error")


def at(function, time, *arguments):
    program["TIME"] = time
    return function(*arguments) if time else 0.0


exact = [at(program["exact"], time) for time in FINE]
reference, first, second, errors = at(program["exact"], AT), [], [], {1: [], 2: []}
for division in DIVISIONS:
    counts = np.arange(0, round(END * division) + 1)
    counts = counts[::max(1, division // 6)]
    times = counts / division
    first.append((times, [at(program["trotter"], time, count, 1) for time, count in zip(times, counts)]))
    second.append((times, [at(program["trotter"], time, count, 2) for time, count in zip(times, counts)]))
    for order in (1, 2):
        errors[order].append(np.log10(abs(at(program["trotter"], AT, round(AT * division), order) - reference)))
    print(division, 10 ** errors[1][-1], 10 ** errors[2][-1], flush=True)

shared = np.unique(np.concatenate([np.round(times, 6) for times, _ in first]))            # all frames of a series share their places
fill = lambda one: [dict(zip(np.round(one[0], 6), rounded(one[1]))).get(time) for time in shared]
places = rounded(np.log2(DIVISIONS))
write("trotter_error", {
    "control": "Step", "labels": [f"$\\delta = 1/{division}$" for division in DIVISIONS], "start": DIVISIONS.index(4), "error": 0.0,
    "panels": [
        {"kind": "curve", "x": {"label": "time $Jt$", "low": 0, "high": END, "ticks": [0, 1, 2, 3, 4]},
         "y": {"label": "$\\langle Y \\rangle$ in the middle", "low": -1, "high": 1, "ticks": [-1, -0.5, 0, 0.5, 1]},
         "series": [{"name": "without steps", "role": "exact", "x": rounded(FINE), "values": rounded(exact)},
                    {"name": "first order", "role": "other", "x": rounded(shared), "frames": [fill(one) for one in first]},
                    {"name": "second order", "role": "pathtube", "x": rounded(shared), "frames": [fill(one) for one in second]}]},
        {"kind": "curve", "x": {"label": "steps in the time $1/J$, $\\log_2$", "low": 0.7, "high": 5.3, "ticks": [1, 2, 3, 4, 5]},
         "y": {"label": "error at $Jt = 2$, $\\log_{10}$", "low": -4, "high": 0.2, "ticks": [-4, -3, -2, -1, 0]}, "position": places,
         "series": [{"name": "first order", "role": "other", "x": places, "values": rounded(errors[1])},
                    {"name": "second order", "role": "pathtube", "x": places, "values": rounded(errors[2])}]}]})
