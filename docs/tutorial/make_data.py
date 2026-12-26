#!/usr/bin/env python3
"""Data of the tutorial page (index.html): computes tutorial_data.js. About one minute on ten CPU cores.

hubbard   3 x 3 Fermi-Hubbard lattice, U = 4J, Neel state with a hole at the centre (4 up, 4 down, 126 x 126 configurations), T = 1.2/J,
          staggered magnetization. The state is stored dense, so that every truncated run can be compared with the exact one.
          tube:  forward, backward and contribution maps in the moving frame at seven times
          track: the tracking engine at several budgets, in the moving frame and on fixed sites
          kernel: the same quench at U = 0, 4J and 8J, without truncation, seen on fixed sites and in the moving frame
echo      Google's 50 circuits on 18 qubits (Zenodo 15640503, CC BY 4.0): the off-diagonal OTOC^(2) with W kept worldlines and random signs
          for the others, computed with the truncation code of this repository, and the published exact values
boss      65 qubits: the 600 values of repro/65q_worldlines (W = 33) next to the processor values of the same Zenodo record
usage: GZIP=/path/OTOC2_circuits.zip GCACHE=/path/gcache python make_data.py OUT.js [hubbard|echo]     (see repro/65q_worldlines/fetch_data.sh)
       with a part named, only that part is recomputed and the rest of OUT.js is kept
needs numpy, scipy, numba"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"): os.environ.setdefault(v, "1")
import base64, itertools, json, multiprocessing as mp, sys, zlib
import numpy as np
from scipy.linalg import expm
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
for s in ("units", "trunc", "waist", "ref"): sys.path.insert(0, os.path.join(ROOT, "rc", s))
HEAD = "window.TUTORIAL="                                             # a script file, so that the page also works when opened from disk
pack = lambda a: base64.b64encode(zlib.compress(np.asarray(a, np.uint8).tobytes(), 9)).decode()

# ---------------------------------------------------------------- Hubbard quench
L, n, U, T, NT = 3, 9, 4.0, 1.2, 60; dt = T / NT; SHOW = list(range(0, NT + 1, 10))
hop = np.zeros((n, n))
for x, y in itertools.product(range(L), repeat=2):
    for a, b in ((1, 0), (0, 1)):
        if x + a < L and y + b < L: i, j = x * L + y, (x + a) * L + y + b; hop[i, j] = hop[j, i] = -1
OCC = np.array(list(itertools.combinations(range(n), 4))); D = len(OCC); INDEX = {tuple(o): i for i, o in enumerate(OCC)}
NUM = np.zeros((D, n)); NUM[np.arange(D)[:, None], OCC] = 1
EPS = np.array([(-1) ** (x + y) for x in range(L) for y in range(L)]); REF = ([0, 2, 6, 8], [1, 3, 5, 7])      # sites of the up and down electrons
ORDER = [r + [i for i in range(n) if i not in r] for r in REF]                                                  # initial occupied, then empty
OBS = ((NUM @ EPS)[:, None] - (NUM @ EPS)[None, :]) / 8; DOUBLE = NUM @ NUM.T
minors = lambda R: np.linalg.det(R[OCC[:, None, :, None], OCC[None, :, None, :]])                               # orbital rotation on determinants
START = np.zeros((D, D), complex); START[INDEX[tuple(REF[0])], INDEX[tuple(REF[1])]] = 1
MOVES = []                                                                                                      # <c_p^+ c_q>: p, q, J, I, sign
for I, o in enumerate(OCC):
    for q in o:
        rest = [p for p in o if p != q]
        for p in range(n):
            if p not in rest: new = sorted(rest + [p]); MOVES.append((p, q, INDEX[tuple(new)], I, (-1) ** (list(o).index(q) + new.index(p))))
MOVES = np.array(MOVES)
to_sites = lambda P, C: minors(C[0]) @ P @ minors(C[1]).T
to_frame = lambda S, C: minors(C[0]).conj().T @ S @ minors(C[1]).conj()
measure = lambda S: float((np.abs(S) ** 2 * OBS).sum())


def step_sites(S, sign=1, sub=1):
    """one time step in the site basis; sign = -1 is the inverse step"""
    a = minors(expm(-1j * sign * hop * dt / 2 / sub)); ph = np.exp(-1j * sign * U * DOUBLE * dt / sub)
    for _ in range(sub): S = a @ (ph * (a @ S @ a.T)) @ a.T
    return S


def natural_frame(P, C):
    """rotate the frame to the natural orbitals of the state, aligned with the previous frame"""
    P0, new = P, []
    for s, M in enumerate((P0 @ P0.conj().T, P0.T @ P0.conj())):
        g = np.zeros((n, n), complex); np.add.at(g, (MOVES[:, 0], MOVES[:, 1]), MOVES[:, 4] * M[MOVES[:, 2], MOVES[:, 3]].conj())
        V = np.linalg.eigh(g.conj())[1][:, ::-1]; W = np.zeros((n, n), complex)
        for cols, block in ((ORDER[s][:4], V[:, :4]), (ORDER[s][4:], V[:, 4:])):
            u, _, z = np.linalg.svd(block[cols].conj().T); W[:, cols] = block @ (u @ z)
        new.append(C[s] @ W); B = minors(W).conj().T; P = B @ P if s == 0 else P @ B.T
    return P, new


def keep(P, m, chi=None, w=0.0):
    """the m configurations of largest score s_d (Eq. 8 of the paper)"""
    s = np.abs(P) ** 2; s = s / s.sum()
    if w: q = np.abs(P) * np.abs(chi); s = s + w * q / q.sum()
    out = np.zeros(P.size, complex); j = np.argpartition(-s.ravel(), min(m, P.size) - 1)[:m]; out[j] = P.ravel()[j]; return out.reshape(P.shape)


def track(m, moving=True, chi=None, w=0.0):
    """evolution kernel + tracking engine: magnetization at every step, kept sets at the SHOW times, frames, final state on sites"""
    C = [np.eye(n, dtype=complex)] * 2; half = expm(-1j * hop * dt / 2); S = START; ms, sets, frames = [measure(S)], [np.abs(START) > 0], [C]
    for t in range(1, NT + 1):
        if moving:                                                    # the frame follows the hopping, the interaction acts on the configurations
            C = [half @ c for c in C]; S = np.exp(-1j * U * DOUBLE * dt) * to_sites(P if t > 1 else START, C); P = to_frame(S, C); C = [half @ c for c in C]
            P, C = natural_frame(P, C); P = keep(P, m, None if chi is None else chi[t], w); S = to_sites(P, C)
        else: P = S = keep(step_sites(S), m)
        ms.append(measure(S)); frames.append(C)
        if t in SHOW: sets.append(np.abs(P) > 0)
    return ms, sets, frames, S


def middle_out(weight):
    """order configurations so that the heavy ones sit in the middle of the picture"""
    r = np.argsort(-weight, kind="stable"); pos = np.empty(D, int); c = D // 2
    for i, a in enumerate(r): pos[a] = c + (i + 1) // 2 * (1 if i % 2 else -1)
    inv = np.empty(D, int); inv[np.clip(pos, 0, D - 1)] = np.arange(D); return inv


AMP = lambda P: np.clip(255 * (1 + np.log10(np.maximum(np.abs(P) / np.abs(P).max(), 1e-12)) / 5), 0, 255)          # five decades of amplitude in 8 bits
def kernel_job(u):
    """number of configurations that hold 90% of the probability, and pictures of the state, on sites and in the moving frame"""
    global U; saved, U = U, float(u); frames = track(D * D)[2]; S, sites, moving = START, [], []
    for t in range(NT + 1):
        if t: S = step_sites(S, sub=4)
        sites.append(S); moving.append(to_frame(S, frames[t]))
    U = saved                                                          # the worker process goes on to other jobs
    k90 = lambda P: int(np.searchsorted(np.cumsum(np.sort(np.abs(P).ravel() ** 2)[::-1]), .9) + 1); out = {}
    for name, X in (("sites", sites), ("frame", moving)):
        w = sum(np.abs(X[t]) ** 2 for t in SHOW); a, b = middle_out(w.sum(1)), middle_out(w.sum(0)); o = np.ix_(a, b)
        out[name] = {"k90": [k90(P) for P in X], "maps": [pack(AMP(X[t])[o]) for t in SHOW], "order": [a.tolist(), b.tolist()]}
    return u, out


KGRID = sorted({int(round(2 ** (i / 4))) for i in range(56)} | {D * D})
def tube_job(_):
    ex = [START]
    for _ in range(NT): ex.append(step_sites(ex[-1], sub=10))
    frames = track(D * D)[2]; back = [None] * (NT + 1); back[NT] = OBS * ex[NT]
    for t in range(NT, 0, -1): back[t - 1] = step_sites(back[t], -1, sub=10)
    rows = {"exact": [measure(S) for S in ex], "K": KGRID, "maps": [], "sum": [], "value": measure(ex[NT]), "need": {}}
    psi = [to_frame(ex[t], frames[t]) for t in SHOW]; chi = [to_frame(back[t], frames[t]) for t in SHOW]; tot = sum(np.abs(p) ** 2 for p in psi)
    iu, id_ = middle_out(tot.sum(1)), middle_out(tot.sum(0)); rows["order"] = [iu.tolist(), id_.tolist()]
    for p, x in zip(psi, chi):
        c = (x.conj() * p).real; row, cur = [], []
        psi_abs, chi_abs = np.abs(p), np.abs(x)
        for f in (psi_abs, chi_abs, np.abs(c)):
            r = np.argsort(-f.ravel(), kind="stable"); rank = np.empty(D * D, int); rank[r] = np.arange(D * D)
            q = c if f is not psi_abs and f is not chi_abs else f ** 2 / (f ** 2).sum()      # share of the state, or the measured value
            cs = np.cumsum(q.ravel()[r]); cur.append([round(float(cs[k - 1]), 5) for k in KGRID])
            row.append([pack(np.searchsorted(KGRID, rank.reshape(D, D) + 1)[np.ix_(iu, id_)]), pack(AMP(f)[np.ix_(iu, id_)])])
        rows["maps"].append(row); rows["sum"].append(cur)
    return rows


BUDGETS = [1, 3, 10, 30, 100, 300, 1000, 2000, 4000, 8000, D * D]
def track_job(a):
    m, moving, w = a
    if not w: ms, sets, frames, S = track(m, moving); return a, ms, sets
    _, _, frames, S = track(m); chi = [None] * (NT + 1); X = OBS * S          # pass 1; the observable carried back through its frames
    for t in range(NT, 0, -1):
        P = to_frame(X, frames[t]); chi[t] = P; X = step_sites(to_sites(keep(P, m), frames[t]), -1)
    ms, sets, _, _ = track(m, True, chi, w); return a, ms, sets


# ---------------------------------------------------------------- echo circuits
NS, NP, WS = 6, 4, list(range(4, 19))
def echo_job(k):
    from google_circ import load
    from trunc21 import pauli_pairs
    from wl21 import Trunc
    from wl_fast import gate_word
    from numba_sv import run_word
    C = load(18, k); pairs = pauli_pairs(18, k, NP); out = []
    for W in WS:
        row = []
        for s in range(NS if W < 18 else 1):
            tr = Trunc(C, W, seed=1000 + s, gsign=True); c4 = [run_word(*gate_word(tr, *p), W) for p in [(None, None)] + pairs]; row.append(round(c4[0] - float(np.mean(c4[1:])), 6))
        out.append(row)
    return k, out


def layout():
    """worldlines of the 18-qubit circuits: gates as (moment, worldline, worldline), the order in which worldlines are kept, M and B"""
    from google_circ import load
    from wl21 import residence_wl, worldlines
    C = load(18, 0); trace, at = worldlines(C); res = residence_wl(C, trace, at); must = {C["qm"]} | {at["L"][q] for q in C["bf"]}
    pos = list(range(18)); paths = [pos[:]]
    for m in C["moments"]:
        for o in m:
            if o[0] == "2q": pos[o[2]], pos[o[3]] = pos[o[3]], pos[o[2]]
        paths.append(pos[:])
    return {"gates": [[t, *map(int, w)] for t, row in enumerate(trace) for w in row if len(w) == 2], "moments": len(trace), "qubits": [list(map(int, q)) for q in C["qubits"]],
            "order": [int(w) for w in sorted(range(18), key=lambda w: (w not in must, -res[w], w))], "M": int(C["qm"]), "B": [int(at["L"][q]) for q in C["bf"]], "holds": paths}


def boss():
    from google_circ import device_offdiag
    V = {}
    for l in open(os.path.join(ROOT, "repro", "65q_worldlines", "reference", "w33_fast_values.tsv")):
        if l[0] != "#": c = l.split("\t"); V.setdefault(int(c[2]), {}).setdefault(int(c[4]), []).append(float(c[7]))
    ours = [float(np.mean(V[k][0]) - np.mean(V[k][1] + V[k][2])) for k in range(50)]
    return {"ours": [round(x, 6) for x in ours], "processor": [round(float(x), 6) for x in device_offdiag(65)]}


def hubbard_part(pool):
    jobs = [(m, mv, 0) for m in BUDGETS for mv in (True, False)] + [(m, True, 3) for m in BUDGETS[:-1]]
    kern = pool.map_async(kernel_job, [0, 4, 8], chunksize=1); tube = pool.map_async(tube_job, [0]); tr = pool.map_async(track_job, jobs, chunksize=1)
    kern, tube, tr = dict(kern.get()), tube.get()[0], tr.get(); orders = {"frame": tube.pop("order"), "sites": kern[4]["sites"]["order"]}; ex = np.array(tube["exact"]); out = {"m": BUDGETS, "runs": {}}
    for k in kern.values(): k["sites"].pop("order"); k["frame"].pop("order")
    for (m, mv, w), ms, sets in tr:
        tag = ("two" if w else "frame") if mv else "sites"; err = float(np.sqrt(np.mean((np.array(ms) - ex) ** 2)))
        r = {"ms": [round(x, 4) for x in ms], "err": round(err, 5)}
        r["sets"] = pack(np.packbits(np.array([s[np.ix_(*orders["frame" if mv else "sites"])] for s in sets])))      # in the order of the pictures of level 1 or 2
        out["runs"].setdefault(tag, {})[m] = r; print(f"{tag:6s} m = {m:6d}  rms error {err:.4f}")
    assert all(out["runs"][t][D * D]["err"] < 2e-3 for t in ("frame", "sites")), "a run without truncation must be exact"
    for u, k in kern.items(): print(f"U = {u}J: configurations for 90% of the probability, on sites / in the moving frame:", [(k["sites"]["k90"][t], k["frame"]["k90"][t]) for t in SHOW])
    for i, t in enumerate(SHOW):
        goal = (1, 1, tube["value"]); need = [next(k for j, k in enumerate(KGRID) if all(abs(v - g) < .01 for v in c[j:])) for c, g in zip(tube["sum"][i], goal)]
        print(f"t = {t * dt:.1f}/J: configurations for 99% of the forward and of the backward state, and for the measured value within 0.01:", need)
    return {"tube": tube, "track": out, "kernel": kern}


def echo_part(pool):
    from google_circ import published_offdiag
    ec = dict(pool.map(echo_job, range(50), chunksize=1)); exact = [round(float(x), 6) for x in published_offdiag(18)]
    for i, W in enumerate(WS):
        x = [np.mean(ec[k][i]) for k in range(50)]
        if np.std(x) < 1e-9: print(f"18 qubits, W = {W:2d}: all values zero, M and B are not connected"); continue
        rho = np.corrcoef(x, exact)[0, 1]; print(f"18 qubits, W = {W:2d}: rho {rho:.4f}, SNR {(2 * (1 - rho)) ** -.5:.2f}")
    b = boss(); print("65 qubits: rho_obs %.4f" % np.corrcoef(b["ours"], b["processor"])[0, 1])
    return {"echo": {"W": WS, "exact": exact, "values": [ec[k] for k in range(50)], "layout": layout()}, "boss": b}


if __name__ == "__main__":
    out, part = sys.argv[1], sys.argv[2:]; data = json.loads(open(out).read()[len(HEAD):]) if part and os.path.exists(out) else {}
    with mp.get_context("spawn").Pool(min(10, os.cpu_count())) as pool:
        for name, f in (("hubbard", hubbard_part), ("echo", echo_part)):
            if not part or name in part: data.update(f(pool))
    open(out, "w").write(HEAD + json.dumps(data, separators=(",", ":")))
