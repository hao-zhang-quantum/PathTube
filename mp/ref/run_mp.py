#!/usr/bin/env python3
"""Driver of the fixed-basis reference: Hubbard quench from a product of nearest-neighbour singlets on an Lx x Ly open lattice (t = 1),
nodes = the singlet dimers plus single sites, fixed node bases, amplitude top-m truncation (single pass) or the two-pass rule.
Writes one line per measurement time: t, kept configurations, cumulative lost weight 1 - Z2, <f_M> for each M, n_d (both normalized).
usage: python run_mp.py Lx Ly U m T [dt order midcap MEAS_EVERY OUT]
defaults: dt 0.01, order 4, midcap 2m (each Taylor term keeps its 2m largest; "none" or 0 = no cap), MEAS_EVERY 0.1 (time), OUT mp_{Lx}x{Ly}_U{U}_m{m}.tsv
environment (site index y*Lx+x):
  DIMERS="2-3,4-5,..." VBS_UP="0" VBS_DN="12"   singlet pairs and single electrons, other sites are holes; the defaults are a 4x4 state
                                                with six singlets and N_up = N_dn = 7 (the code needs N_up = N_dn)
  WILSON="3,4,5,6"                              distances M of the Wilson line
  FTAB_DIR=dir                                  cache of the Wilson tables (npy, keyed by lattice, N and M; 1 GB each at 4x4); default "."
  SEL_W=w                                       > 0 turns on the two-pass rule (mp_twopass.py; 3 is the orbital engine's recipe)
  WTARGET=M, SEL_CHIM, SRC_EVERY, SRC_MODE      Wilson line the adjoint targets (default the first M), chi keeps SEL_CHIM x m (default 1),
                                                sources every k steps (default 1), source form: engine (default) or plain"""
import os, sys, time, hashlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from mp_nodes import NodeSet, vbs_local_vectors
from mp_evolve import NodeBasis, step, product_state
from mp_measure import BareMap, wilson_tables, doublon_density
from mp_twopass import two_pass
a = sys.argv[1:]; Lx, Ly, U, m, T = int(a[0]), int(a[1]), float(a[2]), int(float(a[3])), float(a[4])
dt = float(a[5]) if len(a) > 5 else 0.01; order = int(a[6]) if len(a) > 6 else 4
midcap = ((int(float(a[7])) or None) if a[7] != "none" else None) if len(a) > 7 else 2 * m; every = float(a[8]) if len(a) > 8 else 0.1
out = a[9] if len(a) > 9 else f"mp_{Lx}x{Ly}_U{U:g}_m{m}.tsv"
dim = [tuple(int(x) for x in p.split("-")) for p in os.environ.get("DIMERS", "2-3,4-5,6-7,8-9,10-11,14-15").split(",")]
ups = [int(x) for x in os.environ.get("VBS_UP", "0").split(",") if x]; dns = [int(x) for x in os.environ.get("VBS_DN", "12").split(",") if x]
Ms = [int(x) for x in os.environ.get("WILSON", "3,4,5,6").split(",")]
selw = float(os.environ.get("SEL_W", "0")); wt = int(os.environ.get("WTARGET", str(Ms[0])))
chim = float(os.environ.get("SEL_CHIM", "1")); srce = max(1, int(os.environ.get("SRC_EVERY", "1")))
srcmode = os.environ.get("SRC_MODE", "engine")
if selw > 0: assert wt in Ms, "WTARGET must be one of WILSON"
Ls = Lx * Ly; used = {s for p in dim for s in p}
nodes = [list(p) for p in dim] + [[s] for s in range(Ls) if s not in used]
idx = lambda x, y: y * Lx + x
bonds = [(idx(x, y), idx(x + 1, y)) for y in range(Ly) for x in range(Lx - 1)] + [(idx(x, y), idx(x, y + 1)) for y in range(Ly - 1) for x in range(Lx)]
NU = len(dim) + len(ups); ND = len(dim) + len(dns)
ns = NodeSet(Lx, Ly, nodes, bonds); nb = NodeBasis(ns, U); bm = BareMap(ns, NU, ND)
src = hashlib.md5(b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("mp_nodes.py", "mp_evolve.py", "mp_measure.py", "mp_twopass.py", "run_mp.py"))).hexdigest()
tdir = os.environ.get("FTAB_DIR", "."); F, G = {}, {}
for M in Ms:
    fp = os.path.join(tdir, f"ftab64_{Lx}x{Ly}_N{NU}_M{M}.npy")    # float64 tables
    gp = os.path.join(tdir, f"gtab64_{Lx}x{Ly}_N{NU}_M{M}.npy")
    if os.path.exists(fp) and os.path.exists(gp): F[M], G[M] = np.load(fp), np.load(gp)
    else:
        f_, g_ = wilson_tables(Lx, Ly, bm.strs, (M,), return_g=True); F[M], G[M] = f_[M], g_[M]
        for arr, path in ((F[M], fp), (G[M], gp)):     # atomic: concurrent runs never read half a file
            tmp = f"{path}.tmp{os.getpid()}.npy"; np.save(tmp, arr); os.replace(tmp, path)
nd = doublon_density(Lx, Ly, bm.strs)
keys, amps = product_state(nb, vbs_local_vectors(ns, ups, dns))
def measure(t, lost):
    psi = bm.to_dense(nb, keys, amps); p = np.abs(psi) ** 2; p /= p.sum()
    vals = [float(p @ F[M]) for M in Ms]
    fo.write(f"{t:.4f}\t{keys.size}\t{lost:.6e}\t" + "\t".join(f"{v:.8f}" for v in vals) + f"\t{float(p @ nd):.8f}\n"); fo.flush()
with open(out, "w") as fo:
    fo.write(f"# PathTube plaquette reference engine src_md5 {src} | {Lx}x{Ly} U={U} m={m} T={T} dt={dt} order={order} midcap={midcap} "
             f"nodes={nodes} NU={NU} ND={ND} | SEL_W={selw} WTARGET={wt} SEL_CHIM={chim} SRC_EVERY={srce} SRC_MODE={srcmode} | numpy {np.__version__}\n# t\tkept\tlost(1-Z2)\t" + "\t".join(f"f{M}" for M in Ms) + "\tn_d\n")
    z2 = 1.0; measure(0.0, 0.0); nsteps = int(round(T / dt)); per = max(1, int(round(every / dt))); t0 = time.time()
    chis = two_pass(nb, bm, F[wt], G[wt], keys, amps, dt, nsteps, m, order, midcap, selw, chim, srce, srcmode,
                    log=lambda x: print(f"{x}, wall {time.time() - t0:.0f}s", flush=True)) if selw > 0 else None
    for s in range(1, nsteps + 1):
        keys, amps, lost = step(nb, keys, amps, dt, m, order, midcap, chi=chis[s] if chis else None, w=selw); z2 *= 1.0 - lost
        if s % per == 0:
            measure(s * dt, 1.0 - z2); print(f"t={s * dt:.2f} kept {keys.size} lost {1.0 - z2:.3e} wall {time.time() - t0:.0f}s", flush=True)
