"""Shared helpers of the qubit-unit gates: every gate prints its margin (how far from failing)."""
import os, sys, csv, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, ".."))
from google_circ import load
FAIL = []
def check(name, got, tol):
    """PASS iff got <= tol; prints the margin tol - got (and the ratio) so narrowing margins are visible across versions."""
    ok = got <= tol; print(f"{'PASS' if ok else 'FAIL'} {name}: got {got:.3e} tol {tol:.1e} margin {tol - got:.3e} ({got / tol if tol else 0:.2e} of tol)", flush=True)
    if not ok: FAIL.append(name)
def amax(*a):
    """max that cannot drop a NaN: amax(iterable) or amax(x, y, ...); any non-finite value gives inf (a failing gate)."""
    x = np.array(list(a[0]) if len(a) == 1 else list(a), dtype=float).ravel()
    return float("inf") if x.size == 0 or not np.all(np.isfinite(x)) else float(x.max())
def strings_of(C, k, nsamp):
    rng = np.random.default_rng(4242 + k); return [None] + [(rng.integers(0, 4, C["n"]), rng.integers(0, 4, C["n"])) for _ in range(nsamp)]
def ref_rows():
    return {int(r["circuit"]): r for r in csv.DictReader(open(os.path.join(HERE, "ref_u_18q_plaq.tsv")), delimiter="\t")}
def done():
    print("GATES FAILED: " + ", ".join(FAIL) if FAIL else "ALL PASS", flush=True); sys.exit(1 if FAIL else 0)
