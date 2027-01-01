"""Runs every example, all its changes and its test, and writes what they print to results/. With PathTube installed:

    python guide/run.py [name ...]           the programs
    python guide/run.py --figures [name ...] the numbers in the figures
    python guide/run.py --interface          the code on the interface page, and the signatures

build.py refuses to make a page if a program or the package has changed since."""
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pathtube as pt

import trace_numbers
from source import EXAMPLES, HERE, Example, code_blocks, fingerprint, package_fingerprint

RESULTS = HERE / "results"
PACKAGE = {"package": package_fingerprint(Path(pt.__file__).parent)}


def write(name, record):
    (RESULTS / f"{name}.json").write_text(json.dumps({**PACKAGE, **record}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def output_of(program, *through):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "program.py"
        path.write_text(program, encoding="utf-8")
        run = subprocess.run([sys.executable, *through, str(path)], cwd=folder, capture_output=True, text=True)
    if run.returncode or run.stderr:                      # a warning means that the target error was not reached
        raise RuntimeError(run.stderr)
    return run.stdout.rstrip("\n")


def record_of(program):
    start = time.time()
    output, seconds = output_of(program), round(time.time() - start, 1)
    again, numbers = trace_numbers.numbers(program, output_of(program, trace_numbers.__file__))
    if again != output:
        raise RuntimeError(f"two runs print different numbers:\n{output}\n{again}")
    return {"fingerprint": fingerprint(program), "output": output, "numbers": numbers, "seconds": seconds}


def run(example):
    (RESULTS / f"{example.name}.json").unlink(missing_ok=True)          # so that a failure cannot leave an old result behind
    record = {"program": record_of(example.program), "changes": []}
    print(f"{example.name}: {record['program']['seconds']} s\n{record['program']['output']}", flush=True)
    for change in example.changes:
        record["changes"].append(record_of(change.apply(example.program)))
        print(f"-- {change.title}: {record['changes'][-1]['seconds']} s\n{record['changes'][-1]['output']}", flush=True)
    output_of(example.tested())
    record["test"] = {"fingerprint": fingerprint(example.tested())}
    print("-- test passed", flush=True)
    write(example.name, record)


PLACES = {
    "pt": ["Qubits", "Chain", "SquareLattice", "TriangularLattice", "HoneycombLattice", "HeavyHexLattice", "KagomeLattice", "Lattice", "time_evolution",
           "Circuit", "Circuit.from_openqasm", "expectation", "otoc"],
    "pt.gates": ["pauli_x", "pauli_y", "pauli_z", "hadamard", "rotation", "rotation_x", "rotation_y", "rotation_z", "rotation_xx", "rotation_yy",
                 "rotation_zz", "controlled_not", "controlled_z", "iswap", "fermionic_simulation", "unitary"],
    "qubits": ["all_zeros", "neel_state", "computational_basis_state", "product_state"],
    "evolution": ["then", "adjoint"],
    "problem": ["compute", "time_series", "simulation_plan", "worldlines"],
    "result": ["derivative", "path_tube"]}


def signatures():
    """{place: ["name(arguments)", ...]} from the installed package, so that the page cannot fall behind."""
    owners = {"pt": pt, "pt.gates": pt.gates, "qubits": pt.Qubits, "evolution": pt.Evolution, "problem": pt.ExpectationValue, "result": pt.Result}
    found = {}
    for place, names in PLACES.items():
        found[place] = []
        for name in names:
            thing = owners[place]
            for part in name.split("."):
                thing = getattr(thing, part)
            arguments = [str(argument) for key, argument in inspect.signature(thing).parameters.items() if key != "self" and not key.startswith("_")]
            found[place].append(f"{name}({', '.join(argument for argument in arguments if argument != '*')})")
    return found


def interface():
    """Runs the blocks of the page one after the other, and checks that the mistakes fail with the error that the page names."""
    (RESULTS / "interface.json").unlink(missing_ok=True)
    text, names, blocks = (HERE / "interface.md").read_text(encoding="utf-8"), {}, []
    os.chdir(tempfile.mkdtemp())                       # some blocks write files
    for kind, code in code_blocks(text):
        words = kind.split()
        message = ""
        if words[1] == "run":
            exec(code, names)
        else:
            try:
                exec(code, names)
            except Exception as error:
                if type(error).__name__ != words[2]:
                    raise
                message = f"{words[2]}: {error}"
            if not message:
                raise RuntimeError(f"this should fail with {words[2]}: {code}")
        blocks.append({"fingerprint": fingerprint(code), "message": message})
    write("interface", {"blocks": blocks, "signatures": signatures()})


if __name__ == "__main__":
    if "--interface" in sys.argv:
        interface()
        sys.exit()
    known = sorted(path.stem for path in EXAMPLES.glob("*.py"))
    names = [argument for argument in sys.argv[1:] if not argument.startswith("--")] or known
    if unknown := set(names) - set(known):
        sys.exit(f"no such example: {', '.join(sorted(unknown))}")
    for name in names:
        if "--figures" in sys.argv:
            (RESULTS / f"{name}.figure.json").unlink(missing_ok=True)
            subprocess.run([sys.executable, str(HERE / "figures" / f"{name}.py")], check=True)
        else:
            run(Example(EXAMPLES / f"{name}.py"))
