#!/usr/bin/env python3
"""Readers of PathTube-LC: window runs of the engines and exact windows, all keyed by t rounded to 4
decimals. Window series are per site (m_R = S_R / |R|); the PathTube value is the raw estimator Z2 x <M_s>_normalized.

Window-run file names (one U per file; class letters of the 4x4 windows: c, e, k = hole at the window's centre, edge, corner):
  complete lists (orbital, every configuration kept)   full_U{U}_{a}x{b}_h{h}.res
  truncated orbital runs of a 4x4 class / a 4x5 class   orb_U{U}_{c|e|k}_m{m}.res   orb45_U{U}_h{h}_m{m}.res   (label orb:{m})
  plaquette runs of a 4x4 class                        plq_U{U}_{c|e|k}_k{K}_ms.tsv (mp/tools/measure_ms.py) + plq_U{U}_{c|e|k}_k{K}.out
  exact windows                                        U{U}_{a}x{b}_h{h}.log (the exact sector solver, VERB=1, T 1.2, 60 steps), or a window table
                                                       with rows "a b h M_R(t_0) ... M_R(t_60)", M_R = |R| m_R on t_k = 0.02 k"""
import os, re, glob
import numpy as np
from scipy.interpolate import CubicSpline
from lc.clusters import canon
from lc.expansion import TS

CLASSES_44 = {"c": 10, "e": 7, "k": 15}         # 4x4 classes: local hole at the window centre (2, 2), edge (3, 1), corner (3, 3)
H45 = (9, 11, 13, 15)                            # the four 4x5 classes (local hole index in the 4-wide window)
STEP_SECTORED = re.compile(r"step\s+\d+ ms=([-+0-9.eE]+)")
STEP_MPGPU = re.compile(r"step\s+\d+ t ([0-9.]+) kept \d+ lost \S+ 1-Z2 (\S+)")
KEY_RE = re.compile(r"_(\d+)x(\d+)_h(-?\d+)\.(?:log|res)$")


# ---------------------------------------------------------------- exact windows
def read_window_table(path):
    """{(a, b, h): array M_R(t_k), k = 0..60} from a window table (rows 'a b h M_R(t_0) ... M_R(t_60)', '#' comments)"""
    out = {}
    with open(path) as f:
        for l in f:
            if l.startswith("#") or not l.strip(): continue
            x = l.split(); out[tuple(map(int, x[:3]))] = np.array([float(v) for v in x[3:]])
    return out


def read_sectored_log(path, a, b, h, nsteps=60):
    """array M_R(t_k), k = 0..nsteps, from a sectored log of window (a, b, h) (one 'step k ms=' line per step, the value after step
    k + 1; t_0 is the Neel value |R| - 1 with a hole, |R| without); None if the log does not hold nsteps steps"""
    with open(path) as f:
        ms = [float(v) for v in STEP_SECTORED.findall(f.read())]
    if len(ms) != nsteps: return None
    M0 = a * b - (1 if h >= 0 else 0)
    return np.array([M0] + [a * b * v for v in ms])


class ExactWindows:
    """exact window values for one U: tables (paths with {U}) first, then sectored logs (U{U}_{a}x{b}_h{h}.log in each directory; a
    later directory overrides an earlier one). Incomplete logs are reported ('incomplete <path>') and left out."""

    def __init__(self, U, tables=(), logdirs=()):
        self.table, self.log = {}, {}
        for pat in tables:
            self.table.update(read_window_table(pat.format(U=U)))
        for d in logdirs:
            for f in sorted(glob.glob(os.path.join(d, f"U{U}_*x*_h*.log"))):
                a, b, h = map(int, KEY_RE.search(f).groups())
                v = read_sectored_log(f, a, b, h)
                if v is None: print("incomplete", f); continue
                self.log[(a, b, h)] = v

    def M(self, a, b, h):
        """M_R(t_k) on TS of run (a, b, h), or of another run of its symmetry class if that one is stored (M_R is the same)"""
        for d in (self.table, self.log):
            if (a, b, h) in d: return d[(a, b, h)]
        for d in (self.table, self.log):
            for k in sorted(d):
                if canon(k) == canon((a, b, h)): return d[k]
        raise KeyError(f"no exact window for run {(a, b, h)} or its class")

    def per_site(self, run, a, b):
        """{t: m_R(t)} on TS of run `run` (any member of the class of an a x b window)"""
        v = self.M(*run)
        return {t: v[i] / (a * b) for i, t in enumerate(TS)}

    def runs(self):
        return sorted(set(self.table) | set(self.log))


# ---------------------------------------------------------------- orbital engine
def read_orbital_res(path):
    """orbital results file -> {t: (ms, msN, w)}: raw and normalized M_s per site, w = 1 - Z2 the discarded weight"""
    with open(path) as f:
        rows = [dict(x.split("=", 1) for x in l.rstrip("\n").split("\t")[1:]) for l in f if l.startswith("step\t")]
    return {round(float(r["t"]), 4): (float(r["ms"]), float(r["msN"]), 1.0 - float(r["Z2"])) for r in rows}


def extrap_w(r1, r2):
    """optional, not used for the paper's curves: two runs of one window at budgets m1 < m2, {t: (ms, msN, w)} -> raw ms
    extrapolated linearly in the discarded weight w to w = 0. On the 4x4 classes at U = 4, 8 it cut the window error three- to
    tenfold; it overshoots on 4x5 windows (w ~ 0.1) and fails where w jumps in one step at only one of the two budgets"""
    out = {}
    for t in sorted(set(r1) & set(r2)):
        (a1, _, w1), (a2, _, w2) = r1[t], r2[t]
        out[t] = a2 - w2 * (a1 - a2) / (w1 - w2) if abs(w1 - w2) > 1e-7 else a2
    return out


# ---------------------------------------------------------------- plaquette engine
def read_z2(path):
    """{t: Z2} with Z2(0) = 1, from a plaquette engine log (lines 'step k t T kept n lost x 1-Z2 X') or, when the file has no such
    line, from a two-column table 't 1-Z2' ('#' comments)"""
    with open(path) as f:
        lines = f.read().splitlines()
    z = {0.0: 1.0}
    eng = [m for m in (STEP_MPGPU.match(l) for l in lines) if m]
    if eng:
        for m in eng: z[round(float(m.group(1)), 4)] = 1.0 - float(m.group(2))
    else:
        for l in lines:
            if l.startswith("#") or not l.strip(): continue
            t, w = l.split()
            z[round(float(t), 4)] = 1 - float(w)
    return z


def read_plaquette(ms_tsv, z2src):
    """plaquette run -> {t: (raw ms, normalized ms)}; normalized from measure_ms.py (column 3), raw = Z2 x normalized"""
    z = read_z2(z2src); d = {}
    with open(ms_tsv) as f:
        for l in f:
            if l.startswith("#"): continue
            r = l.split(); t = round(float(r[0]), 4)
            if t not in z: raise ValueError(f"{ms_tsv}: no Z2 at t = {t} in {z2src}")
            d[t] = (z[t] * float(r[2]), float(r[2]))
    return d


def fine(d):
    """a window series on a 0.04 grid (plaquette DUMP_EVERY = 2 at dt 0.02) -> cubic spline onto the 0.02 grid within its range.
    Tested on the exact 4x4 windows (U = 4, 8, three classes): max error 6e-5, ten times below the window errors; the 0.04 points are
    reproduced to rounding (1e-16). Other grids are returned as they are (on a 0.1 grid the spline error would be 1e-3)."""
    t = np.array(sorted(d)); dt = np.min(np.diff(t))
    if not 0.03 < dt < 0.05: return d
    if np.max(np.diff(t)) > 0.05: raise ValueError(f"fine(): gap of {np.max(np.diff(t)):.2f} in a 0.04-grid series")
    tf = np.round(0.02 * np.arange(int(round(t[0] / 0.02)), int(round(t[-1] / 0.02)) + 1), 4)
    y = CubicSpline(t, [d[x] for x in t])(tf)
    return dict(zip(tf, y))


# ---------------------------------------------------------------- window runs by class
def first_dir_with(dirs, pattern):
    return next((d for d in dirs if glob.glob(os.path.join(d, pattern))), None)


def complete_lists(U, dirs):
    """complete-list runs from the first directory holding full_U{U}_*.res -> ({class: {t: raw ms}}, {class: source label});
    the 1x1 window with its hole has no electron (m_R = 0, label 'empty')"""
    d = first_dir_with(dirs, f"full_U{U}_*.res")
    if d is None: raise FileNotFoundError(f"no complete lists full_U{U}_*.res in {dirs}")
    W, src = {}, {}
    for f in sorted(glob.glob(os.path.join(d, f"full_U{U}_*.res"))):
        a, b, h = map(int, KEY_RE.search(f).groups())
        W[canon((a, b, h))] = {t: v[0] for t, v in read_orbital_res(f).items()}
        src[canon((a, b, h))] = "full:" + os.path.basename(os.path.normpath(d))
    W[canon((1, 1, 0))] = {t: 0.0 for t in np.round(0.01 * np.arange(121), 4)}; src[canon((1, 1, 0))] = "empty"
    return W, src


def orbital_runs(files):
    """{label orb:m: (series {t: raw ms}, full rows)}; of two runs with one label, the one reaching further
    in t is kept (the later file on a tie); names not ending in _m{budget}.res are ignored"""
    out = {}
    for f in files:
        mm = re.search(r"_m([0-9.e]+)\.res$", f)
        if mm is None: continue
        r = read_orbital_res(f); d = {t: v[0] for t, v in r.items()}
        lab = "orb:" + mm.group(1)
        if lab not in out or max(d) >= max(out[lab][0]): out[lab] = (d, r)
    return out


def runs_44(U, cl, orb_dirs=(), plq_dirs=(), extra_plq=()):
    """{label: {t: raw ms}} for every PathTube run of the 4x4 class cl (c, e, k) at this U:
    orb:m (orbital), orbx:m1/m2 (extrap_w of two complete-in-time orbital budgets, adjacent in m), plq:K (plaquette, 0.04 grid splined
    by fine(); with several plaquette directories the first one holding a label wins); extra_plq = [(U, cl, K, ms_tsv, z2src)] adds
    plaquette runs under other names, used only for labels the directories lack"""
    files = [f for d in orb_dirs for f in sorted(glob.glob(os.path.join(d, f"orb_U{U}_{cl}_m*.res")))]
    o = orbital_runs(files)
    out = {lab: v[0] for lab, v in o.items()}
    full = {lab: v[1] for lab, v in o.items()}
    ms_ = sorted((l for l in full if max(full[l]) >= 1.2 - 1e-9), key=lambda l: float(l[4:]))
    for m1, m2 in zip(ms_, ms_[1:]):
        out[f"orbx:{m1[4:]}/{m2[4:]}"] = extrap_w(full[m1], full[m2])
    for d in plq_dirs:
        for p in sorted(glob.glob(os.path.join(d, f"plq_U{U}_{cl}_k*_ms.tsv"))):
            mk = re.search(r"_k([0-9.e]+)_ms\.tsv$", p)
            if mk is None: continue
            k = mk.group(1)
            if "plq:" + k in out: continue
            out["plq:" + k] = fine({t: v[0] for t, v in read_plaquette(p, p.replace("_ms.tsv", ".out")).items()})
    for (u, c, k, p, z) in extra_plq:
        if u == U and c == cl and "plq:" + k not in out:
            out["plq:" + k] = fine({t: v[0] for t, v in read_plaquette(p, z).items()})
    return out


def runs_45(U, h, orb_dirs=()):
    """{label orb:m: {t: raw ms}} for every orbital run of the 4x5 class with local hole h"""
    files = [f for d in orb_dirs for f in sorted(glob.glob(os.path.join(d, f"orb45_U{U}_h{h}_m*.res")))]
    return {lab: v[0] for lab, v in orbital_runs(files).items()}


def parse_extra_plq(items):
    """'U:CLASS:K=MS_TSV,Z2FILE' -> (U, CLASS, K, MS_TSV, Z2FILE)"""
    out = []
    for s in items:
        head, files = s.split("=", 1); u, c, k = head.split(":"); p, z = files.split(",")
        out.append((int(u), c, k, p, z))
    return out
