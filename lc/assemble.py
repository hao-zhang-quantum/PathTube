#!/usr/bin/env python3
"""PathTube-LC assembly: read the window runs, run the data gate G-A against the exact windows, list every
4x4 source with its error, and assemble the 5x5 and 6x6 targets (<= 4x4 order, its predecessor, and the next order with 4x5 windows).
Reads data only (seconds).
usage: python lc/assemble.py --exact-table T [T ...] --exact-logs D [D ...] --full D [D ...] [--orb D ...] [--plq D ...]
                             [--plq-run U:CLASS:K=MS_TSV,Z2FILE ...] [--U8 SPEC] [--U4 SPEC] [--spec U:SPEC] [--Us 4,8]
                             [--targets 5,6] [--m45 M] [--save OUTDIR]
  --exact-table   window tables ('a b h M_R(t_0) ... M_R(t_60)'), {U} in the path is replaced by U; they take precedence over the logs
  --exact-logs    directories of sectored logs U{U}_{a}x{b}_h{h}.log (a later directory overrides an earlier one)
  --full          directories of complete lists full_U{U}_*.res; the first one holding files for that U is used
  --orb, --plq    directories of truncated orbital (orb_U{U}_{c|e|k}_m*.res, orb45_U{U}_h{h}_m*.res) and plaquette runs
  --plq-run       a plaquette run under another file name, used only for a label the directories lack
  --U8, --U4      source of each 4x4 class, e.g. c=plq:3e6,e=plq:3e6,k=plq:3e6 (labels as in the source table: orb:m, orbx:m1/m2, plq:K);
                  defaults = the paper's recipe (SPEC); --spec U:SPEC for another U, --Us the values of U to assemble
  --m45           budget of the 4x5 windows in the next order (orbital label orb:M)
  --save OUTDIR   write lc_U{U}_{L}x{L}.tsv (<= 4x4 PathTube-LC and exact-window LC) and lc45_U{U}_{L}x{L}_m{M}.tsv; refused if G-A fails"""
import os, sys, argparse
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lc.clusters import canon, all_keys, classes, representatives, rects, run_key
from lc.expansion import lc, ORDERS
from lc.readers import (ExactWindows, CLASSES_44, H45, complete_lists, runs_44, runs_45, parse_extra_plq)

SPEC = {8: "c=plq:3e6,e=plq:3e6,k=plq:3e6", 4: "c=orb:8.4e6,e=orb:8.4e6,k=orb:8.4e6"}   # the paper's recipe: one unit and budget per U
GA_TOL = 2e-4                                    # G-A: complete lists against the exact windows, max |d m_R| per step


def pt_windows(U, spec, a):
    """PathTube windows: complete lists for <= 12 sites, and for each 4x4 class the source named in spec {class: label}"""
    W, src = complete_lists(U, a.full)
    for cl, lab in spec.items():
        s = runs_44(U, cl, a.orb, a.plq, a.extra)
        if lab not in s: raise KeyError(f"U = {U} class {cl}: no PathTube run labelled {lab} (have {sorted(s)})")
        W[canon((4, 4, CLASSES_44[cl]))], src[canon((4, 4, CLASSES_44[cl]))] = s[lab], lab
    return W, src


def need_45(L):
    """local holes h of the 4x5 classes that occur in the L x L target"""
    cl = {canon(run_key(L, L, R)) for R in rects(L, L, 5, 5) if R[1] * R[3] == 20}
    return [h for h in H45 if canon((4, 5, h)) in cl]


def run_U(U, spec_s, a, REP):
    ex = ExactWindows(U, a.exact_table, a.exact_logs)

    def fallback(k):                             # exact windows stand in only below 20 sites; a 4x5 window must come from PathTube
        if k[0] * k[1] >= 20: raise KeyError(f"no PathTube run for the 4x5 class {canon(k)}")
        return ex.per_site(REP[canon(k)], k[0], k[1])
    spec = dict(x.split("=") for x in spec_s.split(","))
    W, src = pt_windows(U, spec, a)
    cand = []                                    # G-A: complete lists against the exact windows
    for r, s in src.items():
        if not s.startswith("full"): continue
        e = ex.per_site(REP[r], r[0], r[1]); cand.append((max(abs(W[r][t] - e[t]) for t in e if t in W[r]), r))
    worst = max(cand)
    full_lab = next(s for s in src.values() if s.startswith("full"))
    print(f"\n===== U = {U}: G-A complete lists ({sum(1 for s in src.values() if s.startswith('full'))} classes, {full_lab}): max |dms| = {worst[0]:.2e} at {worst[1]}"
          + ("  (pass)" if worst[0] <= GA_TOL else f"  (FAIL, > {GA_TOL:g})"))
    if a.save and worst[0] > GA_TOL: sys.exit(f"G-A failed at U = {U}: nothing saved")
    for cl, h in CLASSES_44.items():             # every available 4x4 source, error against the exact window
        e0 = ex.per_site((4, 4, h), 4, 4)
        for lab, d in sorted(runs_44(U, cl, a.orb, a.plq, a.extra).items()):
            e = {t: d[t] - e0[t] for t in e0 if t in d}; tm = max(e)
            print(f"  4x4 {cl} {lab:11s}{'*' if spec.get(cl) == lab else ' '} err t=0.6/1.0/1.2: " + " ".join(f"{e[t]:+.4f}" if t in e else "   --  " for t in (0.6, 1.0, 1.2)) + f"  (to t={tm:.2f})")
    for L in a.targets:
        for o in ("<=4x4,ab<=12", "<=4x4"):
            ts, pt, fb = lc(W, L, L, ORDERS[o], fallback=fallback); te, exv, _ = lc({}, L, L, ORDERS[o], fallback=fallback); exd = dict(zip(te, exv))
            if fb: raise RuntimeError(f"U = {U} {L}x{L} {o}: windows {sorted(fb)} fell back to exact; every <= 4x4 window must come from PathTube")
            dif = {round(t, 4): pt[i] - exd[t] for i, t in enumerate(ts)}
            print(f"  {L}x{L} {o:13s} PT-LC - exact-LC: " + " ".join(f"t={t:.1f}:{dif[t]:+.4f}" for t in (0.4, 0.6, 0.8, 1.0, 1.2) if t in dif)
                  + f" | to t={max(ts):.2f}, exact fallback classes {len(fb)}")
            if o == "<=4x4": lc44 = (ts, pt, exd)
            if a.save and o == "<=4x4":
                with open(os.path.join(a.save, f"lc_U{U}_{L}x{L}.tsv"), "w") as fo:
                    fo.write(f"# PathTube-LC (<=4x4) vs exact-window LC, U={U}, {L}x{L}; sources {spec_s}; complete lists {full_lab}; exact fallback classes: none; G-A max {worst[0]:.1e}\n# t  M_PT-LC  M_exact-LC\n")
                    for i, t in enumerate(ts): fo.write(f"{t:.2f} {pt[i]:.6f} {exd[t]:.6f}\n")
        m45 = a.m45                              # next order (<= 4x5): 4x5 windows from PathTube
        S45 = {h: runs_45(U, h, a.orb) for h in H45}; have = [h for h in H45 if f"orb:{m45}" in S45[h]]; need = need_45(L)
        if not need: continue                    # a target smaller than 5x5 has no 4x5 window
        if not set(need) <= set(have):
            print(f"  {L}x{L} <=4x5 (m45={m45}): 4x5 classes available {have}, need {'all four' if len(need) == len(H45) else ', '.join(f'(4,5,{h})' for h in need)}"); continue
        W45 = dict(W)
        for h in have: W45[canon((4, 5, h))] = S45[h][f"orb:{m45}"]
        try: ts5, pt5, fb5 = lc(W45, L, L, ORDERS["<=4x5"], amax=5, fallback=fallback)
        except KeyError as e: print(f"  {L}x{L} <=4x5: missing window {e}"); continue
        bad = sorted(r for r in fb5 if max(r[:2]) < 5 or r[0] * r[1] >= 20)          # only the 1x5, 2x5, 3x5 windows may be exact
        if bad: raise RuntimeError(f"U = {U} {L}x{L} <=4x5: unexpected exact fallback {bad}")
        d44 = dict(zip(lc44[0], lc44[1]))
        print(f"  {L}x{L} <=4x5 (4x5 m={m45}) PT-LC(<=4x5) - PT-LC(<=4x4): " + " ".join(f"t={t:.1f}:{pt5[i] - d44[t]:+.4f}" for i, t in enumerate(ts5) if t in (0.4, 0.6, 0.8, 1.0, 1.2) and t in d44)
              + f" | to t={max(ts5):.2f}, exact sub-windows {len(fb5)} classes")
        if a.save:
            with open(os.path.join(a.save, f"lc45_U{U}_{L}x{L}_m{m45}.tsv"), "w") as fo:
                fo.write(f"# PathTube-LC (<=4x5; 4x5 windows PathTube m={m45}), U={U}, {L}x{L}; 4x4 sources {spec_s}; exact 5-wide windows {sorted(fb5)}\n# t  M_PT-LC(<=4x5)\n")
                for i, t in enumerate(ts5): fo.write(f"{t:.2f} {pt5[i]:.6f}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="PathTube-LC assembly: larger lattices from window runs")
    ap.add_argument("--exact-table", nargs="+", default=[], metavar="PATH")
    ap.add_argument("--exact-logs", nargs="+", default=[], metavar="DIR")
    ap.add_argument("--full", nargs="+", required=True, metavar="DIR")
    ap.add_argument("--orb", nargs="+", default=[], metavar="DIR")
    ap.add_argument("--plq", nargs="+", default=[], metavar="DIR")
    ap.add_argument("--plq-run", action="append", default=[], metavar="U:CLASS:K=MS_TSV,Z2FILE")
    ap.add_argument("--U4", default=SPEC[4]); ap.add_argument("--U8", default=SPEC[8])
    ap.add_argument("--spec", action="append", default=[], metavar="U:SPEC", help="source spec for another U")
    ap.add_argument("--Us", default="4,8", help="values of U (comma separated; U other than 4, 8 needs --spec)")
    ap.add_argument("--targets", default="5,6", help="L of the L x L targets (comma separated; 5 and 6: larger targets need hole-free 4x4 windows)")
    ap.add_argument("--m45", default="1e6")
    ap.add_argument("--save", metavar="OUTDIR")
    a = ap.parse_args(argv)
    if a.save: os.makedirs(a.save, exist_ok=True)
    a.extra = parse_extra_plq(a.plq_run); a.targets = [int(x) for x in a.targets.split(",")]
    REP = representatives([k for k in all_keys(tuple((L, L) for L in a.targets), amax=5, bmax=5) if k[:2] != (5, 5)])
    specs = {4: a.U4, 8: a.U8, **{int(x.split(":", 1)[0]): x.split(":", 1)[1] for x in a.spec}}
    for U in [int(x) for x in a.Us.split(",")]:
        run_U(U, specs[U], a, REP)


if __name__ == "__main__":
    main()
