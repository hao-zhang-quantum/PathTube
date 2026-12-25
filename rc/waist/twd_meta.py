"""Bookkeeping of the waist driver tw_dist_k.py (CPU only, no engine import): waist seeds, the output header and its resume check, kept
sets per circuit, short hashes, module provenance. A refusal prints a @@...@@ marker and exits with REFUSE = 3, which means "do not retry"
to the wrapper scripts.

Waist seed of one value (circuit k, sign sample seed, branch br), the seed of the random draws in the compressions:
  v2      a 31-bit hash of (es, n, k, seed, br, neg, the kept set)    (default; the kept set is the one actually used, so residence sets
                                                                       of different W differ too)
  legacy  es + 100003 k + 10007 (seed - SEED0) + 1009 br              (ESEED_MODE=legacy: the older formula, kept to reproduce older values)
The legacy formula gives the same compression draws to configurations that should be independent: the same sign seed in two runs with
different SEED0 gets different draws while different seeds get the same, an antithetic partner (NEG=1) gets its partner's draws, and
every kept set gets the same draws. v2 folds all of these in. It deliberately leaves F, TCUT and R out: runs that differ only there
share their leading replica draws (common random numbers)."""
import hashlib, os

REFUSE = 3
MODES = ("legacy", "v2")
# environment knobs read by the engine (hgt_dist, hgt, hgt_gpu, wl21, this driver) that change values, with their defaults and how the
# code parses them; the header records the effective value (unset and explicitly default are the same). Not recorded: I/O knobs
# (HG_IO_THREADS, HG_GROUP_BYTES, HG_PIPE, HG_DIRECT), W1SLICES (pinned per work directory by its w1slices file, values unchanged),
# knobs only the wl21 gate mode reads (CCE, KADD), ranks, run ids and the kill switches of the resume gate.
ENGINE_ENV = (("W1F16", "bool", "0"), ("PHASE16", "bool", "0"), ("FUSE", "int", "0"), ("HGT_CH", "int", str(1 << 27)), ("HG_GROW", "bool", "1"),
              ("HG_XSYM", "bool", "1"), ("HG_FTAU", "bool", "1"), ("SEL", "str", "res"), ("XP", "str", "cupy"))
ROW_FIELDS = 14          # n W k seed branch F R U se pairs seconds neg signs kept

def refuse(msg):
    print(msg, flush=True); raise SystemExit(REFUSE)

def h8(s):
    return hashlib.md5(s.encode() if isinstance(s, str) else bytes(s)).hexdigest()[:8]

def kept_hash(K):
    return h8(",".join(map(str, sorted(K))))

def engine(env=None):
    """effective values of ENGINE_ENV as the code reads them, 'NAME:value,...'"""
    env = os.environ if env is None else env; out = []
    for k, t, d in ENGINE_ENV:
        v = env.get(k, d); out.append(f"{k}:{('1' if v == '1' else '0') if t == 'bool' else (str(int(v)) if t == 'int' else v)}")
    return ",".join(out)

def check_mode(mode):
    if mode not in MODES: refuse(f"@@BAD_SETTING@@ ESEED_MODE {mode!r}: one of {MODES}")
    return mode

def waist_seed(es, k, seed, S0, br, neg=False, K=None, mode="v2", n=0):
    if mode == "legacy": return es + 100003 * k + 10007 * (seed - S0) + 1009 * br
    check_mode(mode); assert K is not None and n > 0, "v2 seeds need the kept set actually used and n"
    return int(hashlib.md5(f"tw_dist v2|{es}|{n}|{k}|{seed}|{br}|{int(bool(neg))}|{kept_hash(K)}".encode()).hexdigest()[:8], 16) & 0x7FFFFFFF

def read_keptfile(path, W, ks, n):
    """lines 'k: w,w,...' -> {k: sorted kept set}; every circuit in ks must have a line, every set W distinct worldlines in 0..n-1"""
    KF = {}
    for l in open(path):
        if not l.strip() or l.startswith("#"): continue
        a, b = l.split(":"); k = int(a); s = [int(x) for x in b.split(",") if x.strip()]
        if k in KF: refuse(f"@@BAD_KEPTFILE@@ {path}: circuit {k} twice")
        if not len(set(s)) == len(s) == W: refuse(f"@@BAD_KEPTFILE@@ {path}: circuit {k} has {len(s)} entries, {len(set(s))} distinct, W = {W}")
        if not all(0 <= w < n for w in s): refuse(f"@@BAD_KEPTFILE@@ {path}: circuit {k} has worldlines outside 0..{n - 1}")
        KF[k] = sorted(s)
    miss = [k for k in ks if k not in KF]
    if miss: refuse(f"@@BAD_KEPTFILE@@ {path}: no kept set for circuits {miss}")
    return KF

def header(n, W, T_, F, R, dtname, es, NR, KEPT, GS, NEG, kf_path, mode, S0, env=None):
    env = os.environ if env is None else env
    kf = f"{h8(open(kf_path, 'rb').read())}" if kf_path else ""
    kept = "keptfile" if kf_path else (",".join(map(str, sorted(KEPT))) if KEPT else "residence")
    eng = engine(env)
    return (f"# tw_dist n={n} W={W} TCUT={T_} F={F} R={R} DTYPE={dtname} ESEED={es} NR={NR} KEPT={kept} "
            f"GSIGN={int(GS)} NEG={int(NEG)} KEPTFILE={kf} ESEED_MODE={mode} SEED0={S0} ENGINE={eng}")

def check_resume(outU, head):
    """-> set of (k, seed, branch) already written; refuses an existing file written with other settings, holding a value twice, or
    holding a row that does not have all ROW_FIELDS fields"""
    txt = open(outU).read(); lines = txt.splitlines()
    if not lines or lines[0] != head:
        refuse(f"@@HEADER_MISMATCH@@ {outU} was written with other settings:\n  file: {lines[0] if lines else '(empty)'}\n  this: {head}")
    if not txt.endswith("\n"): refuse(f"@@PARTIAL_ROW@@ {outU}: the last row has no line end (a write was cut off); remove that row and rerun")
    done = set()
    for l in lines[1:]:
        if l.startswith("#") or not l.strip(): continue
        r = l.split("\t")
        if len(r) != ROW_FIELDS: refuse(f"@@PARTIAL_ROW@@ {outU}: a row has {len(r)} fields, {ROW_FIELDS} expected: {l[:80]}")
        key = (int(r[2]), int(r[3]), int(r[4]))
        if key in done: refuse(f"@@DUPLICATE_ROW@@ {outU}: value {key} twice")
        done.add(key)
    return done

def work_tag(head, k, seed, br, wseed, out):
    """suffix of the work directory: a resumed value continues only from a directory made with the same settings, waist seed and
    output file (its real path). The output file is in it because a finished value's directory keeps its (empty) stage markers after
    the cleanup: the same value computed again into another OUT under the same WORKROOT and HG_RUNTAG would otherwise find 'complete'
    markers and no data. The driver also leaves a
    CLEANED marker after the cleanup and refuses a directory that has one for a value not yet written (same OUT, rows deleted)."""
    return h8(f"{head}|{os.path.realpath(out)}|{k}|{seed}|{br}|{wseed}")

CLEANED = "cleaned"

def module_md5(mods):
    return " ".join(f"{m.__name__} {h8(open(m.__file__, 'rb').read())}" for m in mods)
