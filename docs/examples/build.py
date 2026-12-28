"""Builds the pages of the example library from texts.py, the scripts in kernel/examples, their printed output in output/, and data/.

    python build.py           builds the pages
    python build.py data      first turns the results of make_data.py into data/*.js

Only the standard library is needed. The pages work from the disk as well as from a server."""
import html
import json
import random
import re
import sys
from pathlib import Path

from texts import GROUPS, PAGES

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parents[1] / "kernel" / "examples"
SOURCE = "https://github.com/hao-zhang-quantum/PathTube/blob/main/kernel/examples/"

HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<meta name="description" content="{description}">
<link rel="stylesheet" href="../tutorial/tutorial.css">
<link rel="stylesheet" href="examples.css">
</head>
<body>
<canvas id="stars" aria-hidden="true"></canvas>
"""


# ---- data ----------------------------------------------------------------------------------------------------------------------------------

def curves(results, names, group, index):
    """{group: [curve for every index]} for the values and for the errors."""
    values, errors = {}, {}
    for key in names:
        found = [results[group(key, i)] for i in index]
        values[key], errors[key] = [curve["values"] for curve in found], [curve["errors"] for curve in found]
    return {"times": found[0].get("times"), "v": values, "e": errors}


def spread(nodes, edges, steps=600):
    """Positions for a network: all nodes repel each other, and connected ones attract."""
    generator = random.Random(5)
    at = [[generator.random(), generator.random()] for _ in range(nodes)]
    for step in range(steps):
        move = [[0.0, 0.0] for _ in range(nodes)]
        for i in range(nodes):
            for j in range(i):
                dx, dy = at[i][0] - at[j][0], at[i][1] - at[j][1]
                push = 0.0055 / (dx * dx + dy * dy + 1e-6)
                move[i][0] += push * dx; move[i][1] += push * dy; move[j][0] -= push * dx; move[j][1] -= push * dy
        for i, j in edges:
            dx, dy = at[i][0] - at[j][0], at[i][1] - at[j][1]
            pull = 9 * (dx * dx + dy * dy) ** 0.5
            move[i][0] -= pull * dx; move[i][1] -= pull * dy; move[j][0] += pull * dx; move[j][1] += pull * dy
        longest = 0.06 * (1 - step / steps) + 0.001
        for position, (dx, dy) in zip(at, move):
            length = (dx * dx + dy * dy) ** 0.5 + 1e-12
            position[0] = min(1.0, max(0.0, position[0] + dx / length * min(longest, 0.05 * length)))
            position[1] = min(1.0, max(0.0, position[1] + dy / length * min(longest, 0.05 * length)))
    return [[round(x, 3), round(y, 3)] for x, y in at]


def data(example, load):
    corner, results = [f"{r} {c}" for r in range(3) for c in range(r, 3)], load(example)
    if example == "ising_quench":
        return curves(results, ["0.5", "1", "2", "3"], lambda field, site: f"{field} {site}", corner)
    if example == "triangular_lattice":
        return curves(results, ["0", "0.5", "1", "1.5"], lambda diagonal, site: f"{diagonal} {site}",
                      [f"{r} {c}" for r in range(6) for c in range(r, 6 - r)])
    if example == "kitaev_honeycomb":
        place = results["1 1 1 map 0"]
        found = {part: curves(results, ["1 1 1", "0.4 0.4 1", "1 1 0.2"], lambda k, i: f"{k} {part} {i}", range(len(place["bonds"][part])))
                 for part in "xyz"}
        return place | {"times": found["x"]["times"]} | {kind: {k: {part: found[part][kind][k] for part in "xyz"} for k in found["x"][kind]}
                                                         for kind in "ve"}
    if example == "kagome_quench":
        return {name: results[f"{name} map"] | {"times": results[f"{name} curve"]["times"], "v": results[f"{name} curve"]["values"],
                                                "e": results[f"{name} curve"]["errors"]} for name in ("kagome", "triangular")}
    if example == "kicked_ising_127":
        return results["0 0"] | {"degrees": [90 * angle / 16 for angle in range(17)],
                                 "v": [[results[f"{steps} {angle}"]["values"] for angle in range(17)] for steps in range(1, 6)]}
    if example == "long_range_ions":
        return curves(results, ["1", "2", "3", "6"], lambda power, distance: f"{power} {distance}", range(1, 9))
    if example == "two_magnons":
        found = curves(results, ["0", "1", "2", "5"], lambda attraction, site: f"{attraction} {site}",
                       [f"{r} {c}" for r in range(8) for c in range(4)])
        return {"times": found["times"], "v": found["v"]}
    if example == "time_crystal":
        found = curves(results, [f"{error} {coupling}" for error in ("0.05", "0.1", "0.15") for coupling in ("0.1", "0.3")],
                       lambda k, site: f"{k} {site}", corner)
        return {"times": list(range(11)), "v": found["v"], "e": found["e"]}
    if example == "quantum_echo":
        return {"v": [[results[f"{layers} {b}"]["value"] for b in range(25)] for layers in range(1, 9)]}
    if example == "worldlines":
        numbers = sorted((key for key in results if key.isdigit() and key != "36"), key=int)
        return {**{key: results["paths"][key] for key in ("paths", "order", "turns")}, "kept": [int(key) for key in numbers],
                "v": [results[key]["value"] for key in numbers], "e": [results[key]["error"] for key in numbers],
                "lines": [results[key]["worldlines"] for key in numbers], "all": load("all_worldlines")["36"]["value"]}
    if example == "maxcut_qaoa":
        edges = [results[f"1 {i}"]["edge"] for i in range(72)]
        return {"nodes": spread(48, edges), "edges": edges, "v": [[results[f"{layers} {i}"]["value"] for i in range(72)] for layers in (1, 2)]}
    if example == "sensitivity_map":
        return sensitivity(results)
    if example == "weak_plaquettes":
        found = curves(results, ["0.1", "0.3", "1"], lambda w, site: f"{w} path_tube {site}", corner)
        windows = {w: results[f"{w} linked_clusters 2 2"] for w in ("0.1", "0.3", "1")}
        points = load("plaquette_points")
        found["w"] = {w: {"v": series["values"], "e": series["errors"]} for w, series in windows.items()}
        found["points"] = {w: {"t": [0] + [h / 2 for h in range(1, 17)], "v": [1] + [points[f"{w} {h}"]["value"] for h in range(1, 17)],
                               "e": [0] + [points[f"{w} {h}"]["error"] for h in range(1, 17)]} for w in ("0.1", "0.3")}
        found["tube"] = {w: {"sums": [sum(tube["contributions"][:2 ** n]) for n in range(14)]} for w, tube in load("path_tube").items()}
        return found
    if example == "growing_windows":
        last = 41                                                                      # up to t = 4, where windows of 20 sites are accurate
        return {"times": results["20"]["times"][:last], "exact": results["20"]["together"][:last],
                "windows": {n: {part: results[n][part][:last] for part in ("alone", "together")} for n in ("4", "6", "8", "10", "12", "14")}}
    raise KeyError(example)


def sensitivity(results, side=7):
    from make_data import images, name
    bonds = [(i, i + 1) for i in range(side ** 2) if (i + 1) % side] + [(i, i + side) for i in range(side * (side - 1))]
    found = {"times": [0.0], "value": [1.0], "error": [0.0], "bonds": bonds, "vf": [[0] * 49], "ef": [[0] * 49], "vb": [[0] * 84], "eb": [[0] * 84]}
    for tenths in ("1", "2", "3", "4", "5"):
        one = results[tenths]
        found["times"].append(int(tenths) / 10); found["value"].append(one["value"]); found["error"].append(one["error"])
        for part, all_sites, letter in (("fields", [(i,) for i in range(49)], "f"), ("bonds", bonds, "b")):
            pairs = [one[part][name(images(sites)[0])] for sites in all_sites]
            found["v" + letter].append([value for value, _ in pairs]); found["e" + letter].append([error for _, error in pairs])
    return found


def short(value, digits=4):
    """Fewer digits, for smaller files."""
    if isinstance(value, dict):
        own = {"e": 5, "error": 5, "ef": 5, "eb": 5, "windows": 6, "exact": 6}
        return {key: short(entry, own.get(key, digits)) for key, entry in value.items()}
    if isinstance(value, (list, tuple)):
        return [short(entry, digits) for entry in value]
    if isinstance(value, float):
        return round(value, digits) + 0.0 if abs(value) < 100 else 99
    return value


def write_data():
    load = lambda name: json.loads((HERE / "results" / f"{name}.json").read_text())
    (HERE / "data").mkdir(exist_ok=True)
    for example in PAGES:
        text = json.dumps(short(data(example, load)), separators=(",", ":"))
        (HERE / "data" / f"{example}.js").write_text(f"(window.DATA = window.DATA || {{}}).{example} = {text};\n")


# ---- pages ---------------------------------------------------------------------------------------------------------------------------------

TOKENS = re.compile(r'(?P<s>"""[\s\S]*?"""|f?"(?:[^"\\\n]|\\.)*")|(?P<c>#[^\n]*)|(?P<k>\b(?:import|from|as|def|return|for|in|if|else|while|with|lambda|and|or|not|True|False|None)'
                    r'\b)'
                    r'|(?P<n>\b\d[\d.e-]*\b)')


def colored(script):
    """The script as HTML, with a color for text, comments, keywords and numbers."""
    parts, last = [], 0
    for match in TOKENS.finditer(script):
        parts += [html.escape(script[last:match.start()]), f'<span class="{match.lastgroup}">{html.escape(match.group())}</span>']
        last = match.end()
    return "".join(parts) + html.escape(script[last:])


def items(texts):
    return "<ul>" + "".join(f"<li>{text}</li>" for text in texts) + "</ul>"


def scripts(*names):
    return "".join(f'<script src="{name}.js"></script>\n' for name in names)


def page(example, before, after):
    text = PAGES[example]
    script, output = (SCRIPTS / f"{example}.py").read_text(), (HERE / "output" / f"{example}.txt").read_text()
    neighbours = [f'<a href="{name}.html">{word}: {PAGES[name]["name"]}</a>' if name else "<span></span>" for name, word in ((before, "Previous"), (after, "Next"))]
    return HEAD.format(title=f'{text["name"]}: PathTube examples', description=html.escape(text["card"])) + f"""<main data-example="{example}">
<nav class="top"><a href="../index.html">PathTube</a><a href="index.html">All examples</a><a href="playground.html">Playground</a></nav>
<h1 data-pixel>{text["name"]}</h1>
<p class="lead">{text["lead"]}</p>
<p class="eq">{text["equation"]}</p>
<div class="box" id="play"></div>
<section><h2 class="plain">What to look for</h2>{items(text["look"])}</section>
<section><h2 class="plain">How it was calculated</h2><p>{text["method"]}</p></section>
<section><h2 class="plain">The script</h2>
<p><a href="{SOURCE}{example}.py">kernel/examples/{example}.py</a> is complete and can be run as it is.</p>
<div class="code"><pre data-copy>{colored(script.rstrip())}</pre></div>
<p>It prints:</p>
<div class="code"><pre class="out">{html.escape(output.rstrip())}</pre></div>
</section>
<section><h2 class="plain">Things to try</h2>{items(text["try_"])}</section>
<nav class="pager">{"".join(neighbours)}</nav>
</main>
""" + scripts("widgets", f"data/{example}", "scenes", "examples") + "</body>\n</html>\n"


def card(name, title, text):
    return (f'<a class="card" href="{name}.html"><canvas width="150" height="130" data-scene="{name}" aria-hidden="true"></canvas>'
            f'<h3>{title}</h3><p>{text}</p></a>\n')


def overview():
    groups = ""
    for title, names in GROUPS:
        cards = "".join(card(name, PAGES[name]["name"], PAGES[name]["card"]) for name in names)
        groups += f'<section><h2 class="plain">{title}</h2>\n<div class="cards">\n{cards}</div></section>\n'
    playground_card = card("playground", "Playground", "Draw the bonds, choose the couplings, and get the script for it.")
    groups += f'<section><h2 class="plain">Your own Hamiltonian</h2>\n<div class="cards">\n{playground_card}</div></section>\n'
    start = "import pathtube as pt\n\n" + "\n".join([
        "qubits      = pt.Qubits(pt.SquareLattice(6, 6))",
        "x, z        = qubits.pauli_x, qubits.pauli_z",
        "hamiltonian = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds) - 3 * sum(x)",
        "evolution   = pt.time_evolution(hamiltonian, duration=0.4)",
        "print(pt.expectation(z[2, 2], qubits.all_zeros(), evolution).compute(target_error=0.01))"])
    return HEAD.format(title="PathTube examples", description="Fourteen calculations with PathTube, each with a short script, an interactive picture and its results.") + f"""<main>
<nav class="top"><a href="../index.html">PathTube</a><a href="../tutorial/index.html">Tutorial: how PathTube works</a></nav>
<h1 data-pixel>Examples</h1>
<p class="lead">Write down a Hamiltonian or a circuit of qubits, an initial state and an observable, and PathTube computes the expectation value with an
estimate of its error. Each picture below is one such calculation. The slider at the bottom of the window moves the time in all of them.</p>
{groups}
<section><h2 class="plain">A complete script</h2>
<p>These lines calculate one point of the first example.</p>
<div class="code"><pre data-copy>{colored(start)}</pre></div>
</section>
<div id="clock"><div class="ctl"></div></div>
</main>
""" + scripts("widgets", *(f"data/{name}" for name in PAGES), "scenes", "overview") + "</body>\n</html>\n"


def playground():
    return HEAD.format(title="Playground: PathTube examples", description="Draw a lattice of up to 12 qubits, choose the couplings, and watch the evolution.") + f"""<main>
<nav class="top"><a href="../index.html">PathTube</a><a href="index.html">All examples</a></nav>
<h1 data-pixel>Playground</h1>
<p class="lead">Your own Hamiltonian on up to 12 qubits. Click on two qubits to add or remove the bond between them. Your browser calculates the evolution
while you change it, and the script below does the same with PathTube, which also handles larger systems.</p>
<p class="eq">H = Σ<sub>bonds</sub> ( J<sub>x</sub> X<sub>i</sub>X<sub>j</sub> + J<sub>y</sub> Y<sub>i</sub>Y<sub>j</sub> + J<sub>z</sub> Z<sub>i</sub>Z<sub>j</sub> ) +
Σ<sub>i</sub> ( h<sub>x</sub> X<sub>i</sub> + h<sub>z</sub> Z<sub>i</sub> )</p>
<div class="box" id="lab"></div>
<section><h2 class="plain">The same calculation with PathTube</h2><div class="code"><pre data-copy id="made"></pre></div></section>
</main>
""" + scripts("widgets", "state_vector", "playground") + "</body>\n</html>\n"


if __name__ == "__main__":
    if "data" in sys.argv[1:]:
        write_data()
    order = [name for _, names in GROUPS for name in names]
    for place, name in enumerate(order):
        neighbours = order[place - 1] if place else None, order[place + 1] if place + 1 < len(order) else None
        (HERE / f"{name}.html").write_text(page(name, *neighbours))
    (HERE / "index.html").write_text(overview())
    (HERE / "playground.html").write_text(playground())
