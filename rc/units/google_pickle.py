#!/usr/bin/env python3
"""Restricted reader for the two pickled circuit sets of Zenodo 15640503 (fig3e: 40 qubits, 22 cycles; fig4a: 65 qubits, 23 cycles),
without cirq and without executing anything from the file.

A pickle names the classes it wants built; an ordinary load imports and calls them, which is how a pickle runs code. Here
find_class returns, for a whitelist (ALLOWED, the names these two files use), inert stand-ins that only
record their arguments and state; any other name stops the load. numpy scalars are decoded from their raw bytes with a whitelisted
dtype; complex numbers use the builtin complex. The result is converted to the cirq-JSON layout of the fig4b/4c circuits and cached,
so that google_circ.load reads 40q and 65q through the same gate matrices and protocol as 18-36q.

usage: python google_pickle.py OUTDIR      (reads $GZIP; writes OUTDIR/{40,65}/circuit_<k>.json and OUTDIR/{40,65}/meta.json)"""
import io, json, os, pickle, struct, sys, zipfile

SETS = {40: ("OTOC2_circuits/fig3e_otoc2_40q22c", "circuits_cycle_22_ideal", 22, 2, "otoc2_subtracted_precomputed", "exact"),
        65: ("OTOC2_circuits/fig4a_otoc2_65q23c", "circuits_cycle_23_1020_iswaps", 23, 1, "otoc2_subtracted_experiment", "experiment")}
ALLOWED = {"cirq.circuits.circuit": {"Circuit"}, "cirq.circuits.moment": {"Moment"}, "cirq.ops.gate_operation": {"GateOperation"},
           "cirq.ops.phased_x_gate": {"PhasedXPowGate"}, "cirq.ops.fsim_gate": {"PhasedFSimGate"}, "cirq.devices.grid_qubit": {"GridQubit"},
           "cirq.ops.pauli_string": {"SingleQubitPauliStringGateOperation"}, "cirq.ops.pauli_gates": {"_PauliX", "_PauliY", "_PauliZ"},
           "cirq.ops.measurement_gate": {"MeasurementGate"}, "cirq.value.measurement_key": {"MeasurementKey"},
           "numpy.core.multiarray": {"scalar"}, "numpy": {"dtype"}, "builtins": {"complex"}}
DTYPES = {"f8": "<d", "f4": "<f", "i8": "<q", "i4": "<i", "c16": "<dd", "c8": "<ff", "b1": "<?"}


class Inert:
    """stand-in for a whitelisted class: keeps constructor arguments and pickled state, has no behaviour"""
    kind = "?"
    def __new__(cls, *args, **kw):
        o = object.__new__(cls); o.args, o.state = args, None; return o
    def __init__(self, *args, **kw): pass
    def __setstate__(self, state): self.state = state


class Dtype:
    def __init__(self, name, *rest): self.name = name
    def __setstate__(self, state): pass


def scalar(dtype, raw):
    fmt = DTYPES.get(dtype.name)
    if fmt is None: raise pickle.UnpicklingError(f"numpy scalar of dtype {dtype.name} not allowed")
    v = struct.unpack(fmt, raw)
    return complex(*v) if len(v) == 2 else v[0]


class Restricted(pickle.Unpickler):
    cache = {}
    def find_class(self, module, name):
        if name not in ALLOWED.get(module, ()): raise pickle.UnpicklingError(f"refused: {module}.{name}")
        if (module, name) == ("numpy.core.multiarray", "scalar"): return scalar
        if (module, name) == ("numpy", "dtype"): return Dtype
        if (module, name) == ("builtins", "complex"): return complex
        key = f"{module}.{name}"
        if key not in self.cache: self.cache[key] = type(name, (Inert,), {"kind": name})
        return self.cache[key]
    def persistent_load(self, pid): raise pickle.UnpicklingError("persistent ids not allowed")


def st(o, *names):
    """field of an inert object: from its pickled state dict (with or without the leading underscore) or its constructor args"""
    s = o.state if isinstance(o.state, dict) else (o.state[1] if isinstance(o.state, tuple) and len(o.state) == 2 and isinstance(o.state[1], dict) else {})
    for n in names:
        for k in (n, "_" + n):
            if k in s: return s[k]
    raise KeyError(f"{o.kind}: none of {names} in {sorted(s)}")


def qubit(q):
    if q.args and len(q.args) >= 2: return {"row": int(q.args[0]), "col": int(q.args[1])}
    return {"row": int(st(q, "row")), "col": int(st(q, "col"))}


def num(x): return float(x.real) if isinstance(x, complex) else float(x)


def to_json(circ):
    """inert Circuit -> the cirq-JSON layout google_circ.load reads (moments / operations / gate / qubits)"""
    moments = []
    for m in st(circ, "moments"):
        ops = []
        for op in st(m, "operations"):
            if op.kind == "GateOperation":
                g = st(op, "gate"); qs = [qubit(q) for q in st(op, "qubits")]
                if g.kind == "PhasedXPowGate":
                    gate = {"cirq_type": "PhasedXPowGate", "exponent": num(st(g, "exponent")), "phase_exponent": num(st(g, "phase_exponent"))}
                    if num(st(g, "global_shift")) != 0.0: raise ValueError("PhasedXPowGate with a global shift")
                elif g.kind == "PhasedFSimGate":
                    gate = {"cirq_type": "PhasedFSimGate", **{k: num(st(g, k)) for k in ("theta", "zeta", "chi", "gamma", "phi")}}
                elif g.kind == "MeasurementGate":
                    gate = {"cirq_type": "MeasurementGate"}
                else: raise ValueError(f"unexpected gate {g.kind}")
                ops.append({"cirq_type": "GateOperation", "gate": gate, "qubits": qs})
            elif op.kind == "SingleQubitPauliStringGateOperation":          # the butterfly X: state _gate (a Pauli) and _qubits
                qs = st(op, "qubits")
                if len(qs) != 1: raise ValueError("Pauli operation on more than one qubit")
                ops.append({"cirq_type": "SingleQubitPauliStringGateOperation", "pauli": {"cirq_type": st(op, "gate").kind}, "qubit": qubit(qs[0])})
            else: raise ValueError(f"unexpected operation {op.kind}")
        moments.append({"cirq_type": "Moment", "operations": ops})
    return {"cirq_type": "Circuit", "moments": moments}


def published(zipf, d, name):
    import ast, re
    t = zipf.read(f"{d}/run.py").decode(); m = re.search(rf"^{name}\s*=\s*np\.array\((\[.*?\])\)", t, re.M | re.S)
    return [float(x) for x in ast.literal_eval(m.group(1))]                 # a literal list of floats; nothing is executed


def main():
    out = sys.argv[1]; z = zipfile.ZipFile(os.environ["GZIP"])
    for nq, (d, fn, depth, shift, arr, what) in SETS.items():
        circs = Restricted(io.BytesIO(z.read(f"{d}/{fn}"))).load()
        if not isinstance(circs, list): raise ValueError("top level is not a list")
        os.makedirs(os.path.join(out, str(nq)), exist_ok=True)
        for k, c in enumerate(circs):
            json.dump(to_json(c), open(os.path.join(out, str(nq), f"circuit_{k}.json"), "w"))
        vals = published(z, d, arr)
        json.dump({"n_circuits": len(circs), "depth": depth, "shift": shift, "values": vals, "values_are": what, "source": f"{d}/run.py:{arr}"},
                  open(os.path.join(out, str(nq), "meta.json"), "w"), indent=1)
        print(f"{nq}q: {len(circs)} circuits, depth {depth}, insertion shift {shift}, {len(vals)} {what} values -> {out}/{nq}")


if __name__ == "__main__":
    main()
