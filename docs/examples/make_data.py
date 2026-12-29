"""Computes what the pages of the example library show, with the functions of the scripts in kernel/examples.

    python make_data.py [processes]            -> results/<example>.json     (about 10 minutes with 10 processes of 8 threads)
    python build.py                            -> the pages
"""
import json
import multiprocessing
import sys
import time
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "kernel" / "examples"), str(HERE.parents[1] / "kernel")]

import growing_windows
import ising_quench
import kagome_quench
import kicked_ising_127
import kitaev_honeycomb
import long_range_ions
import maxcut_qaoa
import quantum_echo
import sensitivity_map
import time_crystal
import triangular_lattice
import two_magnons
import weak_plaquettes
import worldlines
import pathtube as pt
from pathtube.linked_cluster import WindowProblems, window_families

warnings.simplefilter("ignore")
TIMES = {"ising_quench": (0.8, 0.02), "triangular_lattice": (1.6, 0.04), "kitaev_honeycomb": (0.6, 0.02), "long_range_ions": (1.5, 0.025),
         "kagome_quench": (1.6, 0.04), "two_magnons": (12.0, 0.05), "weak_plaquettes": (8.0, 0.1)}


def in_windows(expectation):
    """20 qubits are enough for a picture, and larger windows would take much longer."""
    return curve(expectation, target_error=0.01, largest_window=20)


def curve(expectation, **options):
    series = expectation.time_series(**options)
    return {"times": series.times, "values": series.values, "errors": series.estimated_errors}


def number(expectation, **options):
    return number_and_error(expectation.compute(**options))


def number_and_error(result):
    return {"value": result.value, "error": result.estimated_error, "method": result.method()}


# ---- one function for every kind of calculation; the keys of the jobs are their arguments --------------------------------------------------

def ising(field, row, column):
    return in_windows(ising_quench.magnetization(row, column, field, *TIMES["ising_quench"]))


def triangular(diagonal, row, column):
    return in_windows(triangular_lattice.magnetization(row, column, diagonal, *TIMES["triangular_lattice"]))


def geometry(lattice, bonds=None):
    return {"sites": lattice.coordinates, "bonds": bonds or lattice.bonds}


def kagome(name, part):
    """The curve for a spin in the middle of a large lattice, or a smaller lattice for the picture, with the number of 120 degrees for every spin."""
    if part == "map":
        lattice, third = {"kagome": kagome_quench.kagome(4, 4), "triangular": kagome_quench.triangular(6, 7)}[name]
        assert all(third(*lattice.position(i)) != third(*lattice.position(j)) for i, j in lattice.bonds)
        return geometry(lattice) | {"thirds": [third(*lattice.position(site)) for site in range(len(lattice))]}
    lattice, third = {"kagome": kagome_quench.kagome(6, 6), "triangular": kagome_quench.triangular(9, 9)}[name]
    return in_windows(kagome_quench.order(lattice, third, *TIMES["kagome_quench"]))


def eagle(steps, angle):
    """Z of all qubits after a number of steps, for an angle in units of pi/32. For 0 steps, where the qubits are."""
    if steps == 0:
        lines = [range(14)] + 5 * [range(15)] + [range(1, 15)]
        joined = [[(place, 2 * line + 1) for place in range(line % 2 * 2, 15, 4)] for line in range(6)] + [[]]
        return {"sites": [site for line in range(7) for site in [(place, 2 * line) for place in lines[line]] + joined[line]],
                "bonds": kicked_ising_127.eagle()}
    results = [kicked_ising_127.magnetization(round(np.pi * angle / 32, 8), steps, qubit).compute(target_error=0.01) for qubit in range(127)]
    return {"values": [result.value for result in results], "errors": [result.estimated_error for result in results]}


def kitaev(kx, ky, kz, component, index):
    if component == "map":
        return geometry(kitaev_honeycomb.lattice, kitaev_honeycomb.bonds)
    bond = kitaev_honeycomb.bonds[component][index]
    return in_windows(kitaev_honeycomb.correlation(component, *bond, (kx, ky, kz), *TIMES["kitaev_honeycomb"]))


def ions(power, distance):
    return curve(long_range_ions.correlation(distance, power, *TIMES["long_range_ions"]), method="state_vector")


def magnons(attraction, row, column):
    found = curve(two_magnons.flipped(row, column, attraction, *TIMES["two_magnons"]), method="state_vector")
    return {name: values[::4] for name, values in found.items()}


def crystal(kick_error, coupling, row, column):
    """With strong interactions one calculation per period, because compute() is more accurate at late times than time_series()."""
    if coupling > 0.2:
        found = [number(time_crystal.magnetization(row, column, kick_error, coupling, periods), target_error=0.01, method="path_tube",
                        max_configurations=16384) for periods in range(1, 11)]
        return {"values": [1.0] + [one["value"] for one in found], "errors": [0.0] + [one["error"] for one in found]}
    found = curve(time_crystal.magnetization(row, column, kick_error, coupling, 10), target_error=0.02, largest_window=25)
    whole = [int(np.abs(found["times"] - period).argmin()) for period in range(11)]
    return {"values": found["values"][whole], "errors": found["errors"][whole]}


def echo(layers, butterfly):
    return number(quantum_echo.correlator(butterfly, layers), target_error=0.01)


def kept_worldlines(number):
    """The value with this number of worldlines, or where they are: before the first layer, after each of the ten, and on the way back."""
    problem = worldlines.correlator()
    if number == "paths":
        lines, there = problem.worldlines(), [list(range(36))]
        for layers in range(1, 11):             # lines.paths turns back earlier, since PathTube leaves out the gates that cancel in the echo
            at = list(range(36))
            for first, second in (gate.qubits for gate in worldlines.random_circuit(layers).gates if len(gate.qubits) == 2):
                at[first], at[second] = at[second], at[first]
            there.append([at.index(start) for start in range(36)])
        letters = {pt.gates.rotation(letter, 0, np.pi / 2).matrix.tobytes(): letter for letter in "XYZ"}
        turns = [[letters[gate.matrix.tobytes()] for gate in worldlines.random_circuit(10).gates if gate.qubits == (qubit,)] for qubit in range(36)]
        return {"order": lines.order, "paths": dict(enumerate(zip(*there, *there[-2::-1]))), "turns": ["".join(layer) for layer in zip(*turns)]}
    result = problem.compute(kept_worldlines=number)
    return {"value": result.value, "error": result.estimated_error, "worldlines": result.kept_worldlines}


def all_worldlines(number):
    """Without random signs, but with configurations that are selected at random. Takes 200 GB of memory and 75 minutes with 48 threads."""
    return number_and_error(worldlines.correlator().compute(kept_worldlines=number, memory_limit="207GB", max_configurations=2.7e8, random_draws=2))


def qaoa(layers, index):
    edges = maxcut_qaoa.random_graph()
    problem = maxcut_qaoa.cut(edges, edges[index], layers)
    return number(problem, target_error=0.001) | {"qubits": problem.simulation_plan().active_qubits, "edge": edges[index]}


def sensitivity(tenths):
    """The derivatives for one time: with respect to the fields and bonds that are not related by a symmetry of the square."""
    lattice, x, z = sensitivity_map.lattice, sensitivity_map.x, sensitivity_map.z
    result = sensitivity_map.magnetization(tenths / 10).compute(target_error=0.01)
    found = {"value": result.value, "error": result.estimated_error, "fields": {}, "bonds": {}}
    for site in {images([site])[0] for site in range(49)}:
        found["fields"][name(site)] = result.derivative(with_respect_to=-x[site[0]])
    for bond in {images(bond)[0] for bond in lattice.bonds}:
        found["bonds"][name(bond)] = result.derivative(with_respect_to=-z[bond[0]] * z[bond[1]])
    for part in ("fields", "bonds"):
        found[part] = {key: (derivative.value, derivative.estimated_error) for key, derivative in found[part].items()}
    return found


def images(sites, side=7):
    """The images of a site or a bond under the eight symmetries of the square, in increasing order."""
    found = set()
    for transposed in (False, True):
        for flip_rows in (False, True):
            for flip_columns in (False, True):
                image = []
                for site in sites:
                    row, column = divmod(site, side)
                    row, column = (column, row) if transposed else (row, column)
                    row, column = (side - 1 - row if flip_rows else row), (side - 1 - column if flip_columns else column)
                    image.append(row * side + column)
                found.add(tuple(sorted(image)))
    return sorted(found)


def name(sites):
    return "-".join(map(str, sites))


def plaquettes(weak, method, row, column):
    problem = weak_plaquettes.magnetization(row, column, weak, *TIMES["weak_plaquettes"])
    if method == "path_tube":
        return curve(problem, target_error=0.01, method=method, max_configurations=8192)
    return curve(problem, target_error=0.01, method=method, largest_window=25)


def point(weak, halves):
    """compute() looks back from the final time, and is more accurate than time_series()."""
    return number(weak_plaquettes.magnetization(2, 2, weak, halves / 2, 0.1), target_error=0.01, method="path_tube", max_configurations=16384)


def tube(weak):
    result = weak_plaquettes.magnetization(2, 2, weak, 4.0, 0.1).compute(max_configurations=8192)
    return {"value": result.value, "error": result.estimated_error, "contributions": result.path_tube(time=2.0).contributions}


def windows(length):
    """The value from all windows of one length, and from the window in the middle alone, at every time."""
    problem = growing_windows.magnetization(40, 5.0, 0.05)
    times = np.linspace(0, 5, 51)
    alone = growing_windows.magnetization(length, 5.0, 0.05).time_series(method="state_vector")
    return {"times": times, "together": WindowProblems(problem, times, window_families(problem, length), 4e9).value(length),
            "alone": np.interp(times, alone.times, alone.values)}


CORNER = [(row, column) for row in range(3) for column in range(row, 3)]       # sites of a 6 x 6 lattice that no symmetry relates
JOBS = {
    "ising_quench": (ising, [(field, *site) for field in (0.5, 1, 2, 3) for site in CORNER]),
    "triangular_lattice": (triangular, [(diagonal, row, column) for diagonal in (0, 0.5, 1, 1.5)
                                        for row in range(6) for column in range(row, 6 - row)]),
    "kagome_quench": (kagome, [(name, part) for name in ("kagome", "triangular") for part in ("map", "curve")]),
    "kicked_ising_127": (eagle, [(0, 0)] + [(steps, angle) for steps in range(1, 6) for angle in range(17)]),
    "kitaev_honeycomb": (kitaev, [(1, 1, 1, "map", 0)] + [(*couplings, component, index) for couplings in ((1, 1, 1), (0.4, 0.4, 1), (1, 1, 0.2))
                                                         for component in "xyz" for index in range(len(kitaev_honeycomb.bonds[component]))]),
    "long_range_ions": (ions, [(power, distance) for power in (1, 2, 3, 6) for distance in range(1, 9)]),
    "two_magnons": (magnons, [(attraction, row, column) for attraction in (0, 1, 2, 5) for row in range(8) for column in range(4)]),
    "time_crystal": (crystal, [(error, coupling, *site) for error in (0.05, 0.1, 0.15) for coupling in (0.1, 0.3) for site in CORNER]),
    "quantum_echo": (echo, [(layers, butterfly) for layers in range(1, 9) for butterfly in range(25)]),
    "worldlines": (kept_worldlines, [(number,) for number in ("paths", 4, 5, 6, 7, 8, 9, 10, 11, 12)]),
    "all_worldlines": (all_worldlines, [(36,)]),
    "maxcut_qaoa": (qaoa, [(layers, index) for layers in (1, 2) for index in range(72)]),
    "sensitivity_map": (sensitivity, [(tenths,) for tenths in (1, 2, 3, 4, 5)]),
    "weak_plaquettes": (plaquettes, [(weak, method, *site) for weak in (0.1, 0.3, 1) for method in ("path_tube", "linked_clusters")
                                     for site in CORNER]),
    "plaquette_points": (point, [(weak, halves) for halves in range(16, 0, -1) for weak in (0.1, 0.3)]),
    "path_tube": (tube, [(0.1,), (0.3,), (1,)]),
    "growing_windows": (windows, [(length,) for length in (4, 6, 8, 10, 12, 14, 20)]),
}


def plain(value):
    if isinstance(value, dict):
        return {key: plain(entry) for key, entry in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(entry) for entry in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.6g}") if np.isfinite(value) else None
    return int(value) if isinstance(value, np.integer) else value


def run(job):
    example, arguments = job
    started = time.time()
    found = plain(JOBS[example][0](*arguments))
    print(f"{example} {arguments} {time.time() - started:.0f} s", flush=True)
    return example, " ".join(map(str, arguments)), found


if __name__ == "__main__":
    processes = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    wanted = sys.argv[2:] or [example for example in JOBS if example != "all_worldlines"]       # this one only if it is asked for
    slowest_first = sorted(((example, arguments) for example in wanted for arguments in JOBS[example][1]),
                           key=lambda job: job[0] not in ("plaquette_points", "time_crystal", "weak_plaquettes", "path_tube", "sensitivity_map"))
    results = {example: {} for example in wanted}
    (HERE / "results").mkdir(exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(processes, maxtasksperchild=8) as pool:
        for example, key, found in pool.imap_unordered(run, slowest_first):
            results[example][key] = found
            if len(results[example]) == len(JOBS[example][1]):
                (HERE / "results" / f"{example}.json").write_text(json.dumps(results[example]))
