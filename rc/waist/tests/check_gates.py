#!/usr/bin/env python3
"""Pass/fail and margins for the rc/trunc and rc/waist gates. Reads the log written by run_gates.sh (sections start
with '## NAME'), applies the tolerances below to every printed number, prints one canonical line per check (no timings, so two
runs can be compared character by character) and exits 0 iff every check passes and every expected section reported.
  G1 / GB / GF2   GPU vs dense reference          c128 <= 1e-12, c64 <= 1e-5
  GF1             no flips = rule D                <= 1e-12; in section T4neg (every base sign negated) at least one branch >= 1e-6
  GF3             flips forced outside the cones   <= 1e-12 (a cone with no cut gate outside it is reported as INFO, nothing to check)
  every gate process must exit 0 (RC lines) and print its completion marker; any unparsed gate line fails; every section prints exactly
  the number of checked lines in COUNT (a gate script that silently stops printing a check fails here)
  T3all           KADD=all equals the original circuit's c4_exact -0.059696503338 (printed to 12 decimals)  <= 1e-11
  HT1             staircase-cut chain vs dense circuit  every |diff| < 1e-10
  TW1             direct vs dense frame circuit, engine exact chain vs direct  <= 1e-10
  TW2, TW4        compressed estimates within 5 standard errors of the exact value
  TW3             distributed engine vs direct: <= 1e-10 (exact flags), <= 2e-5 (W1F16 1: production flags)
  BG              norm2 relative <= 1e-12, f16c difference == 0, tau relative <= 1e-6, draw 'all checks ok' within 6 sd
  WL              the check lines of the python gate scripts (K1, T5, W5, F1, F4, F8, F9, B1, F10, G10):
                  'identical' lines must say True; 'max |diff|' lines <= 1e-12 (T5: same code path)
                  and <= 1e-10 (W5: exact waist chain against the direct state vector, as TW1); a resumed value against the uninterrupted one
                  <= 1e-12 (same code path and waist seed)
  M1, R1          lines written by run_gates.sh: generated engine md5 = committed; R1 against the stored 65-qubit record (or SKIP):
                  c4 and off_per_sample <= 1e-11 (the last bits depend on the GPU model; an A100 differs from the record by 2.7e-12),
                  removed and kept identical
Canonical lines bin differences below 1e-14 and print other floats to 6 significant digits; the W5 differences between the exact waist
chain and the direct state vector (two GPU routes, about 3e-13, last digits vary between runs) and the F4, F9, B1, G10 differences (GPU routes
against each other or against 1) show their decade only. The full values go to DETAIL.
Without GCACHE (circuits and reference values of 40 and 65 qubits) one 'SKIP F8c' line and 19 'SKIP F10' lines are accepted: the
sections then expect that many checked lines fewer, and the lines are printed as SKIP; 'SKIP F9 reference' fails (the package carries the reference), as 'SKIP F6 reference' does.
usage: python check_gates.py LOG [DETAIL]"""
import re, sys, math
EXPECT = ["M1", "T1", "T2", "T3", "T3all", "T4", "T4neg", "W1", "W2", "W3", "W3prod", "W3chunk", "W4", "K1", "T5", "W5", "F1", "F4", "F8", "F9", "B1", "F10", "G10", "R1"]
RUNS = {"M1": 1, "T1": 1, "T2": 3, "T3": 2, "T3all": 1, "T4": 1, "T4neg": 1, "W1": 1, "W2": 1, "W3": 1, "W3prod": 1, "W3chunk": 1, "W4": 1, "K1": 1, "T5": 1, "W5": 1, "F1": 1, "F4": 1, "F8": 1, "F9": 1, "B1": 1, "F10": 1, "G10": 1, "R1": 2}   # R1: the flip21 run and the record comparison
COUNT = {"M1": 2, "T1": 4, "T2": 12, "T3": 8, "T3all": 5, "T4": 10, "T4neg": 5, "W1": 42, "W2": 9, "W3": 2, "W3prod": 2, "W3chunk": 4, "W4": 7,
         "K1": 44, "T5": 9, "W5": 22, "F1": 12, "F4": 9, "F8": 15, "F9": 7, "B1": 9, "F10": 66, "G10": 15, "R1": 4}   # checked lines per section (T4neg includes the negated-signs check)
DONE = {"T1": 1, "T2": 3, "T3": 2, "T3all": 1, "T4": 1, "T4neg": 1, "W1": 1, "W2": 1, "W3": 1, "W3prod": 1, "W3chunk": 1, "W4": 1, "K1": 1, "T5": 1, "W5": 1, "F1": 1, "F4": 1, "F8": 1, "F9": 1, "B1": 1, "F10": 1, "G10": 1}   # @@GATE_DONE@@ (W1: @@HT1_DONE@@)
GATE_LINE = re.compile(r"(G1|GB|GF[123]|HT1|TW[1-4]|BG|M1|R1|WL) ")
nrc, ndone, r1skip, skipped = {}, {}, False, {}
sec, out, bad, seen, neg_max = None, [], 0, set(), 0.0
FLOOR = 1e-14     # differences below this are double rounding; they vary between runs (GPU atomic sums), so the canonical line bins them
detail = []
def cv(v): return ("<1e-14" if 0 <= v < FLOOR else f"{v:.6g}") if isinstance(v, float) else repr(v)
def decade(v): return 10.0 ** math.ceil(math.log10(v))
def chk(name, ok, val, tol, how):
    global bad
    bad += 0 if ok else 1
    detail.append(f"{'PASS' if ok else 'FAIL'}  {sec:8s} {name}  value {val!r}  tol {tol!r}")
    if how == "led" and val >= FLOOR:       # two GPU routes against each other: the last digits vary between runs, the canonical line shows the decade
        out.append(f"{'PASS' if ok else 'FAIL'}  {sec:8s} {name}  value <{decade(val):.0e}  tol {cv(tol)}  margin > {tol / decade(val):.0e}x"); return
    if how == "led": how = "le"
    if how == "le": margin = f"margin {tol / val:.1e}x" if val >= FLOOR else f"margin > {tol / FLOOR:.0e}x"
    elif how == "ge": margin = f"margin {val / tol:.1e}x"
    elif how == "z": margin = f"margin {tol - abs(val):.2f} sd"
    elif how == "gt0": margin = f"{val} flips drawn"
    else: margin = ""
    out.append(f"{'PASS' if ok else 'FAIL'}  {sec:8s} {name}  value {cv(val)}  tol {cv(tol)}  {margin}")
num = r"([+-]?\d+\.\d+(?:e[+-]?\d+)?)"; sci = r"(\d+\.\d+e[+-]\d+)"
for line in open(sys.argv[1], errors="replace"):
    line = line.rstrip("\n")
    if line.startswith("## "): sec = line[3:].split()[0]; seen.add(sec); continue
    if sec is None: continue
    m = re.match(r"(G1|GB) (\d+q k \d+ W \d+) .*br (\d+) (c128|c64): GPU " + num + r" .*\|diff\| " + sci, line)
    if m:
        d = float(m.group(6)); tol = 1e-12 if m.group(4) == "c128" else 1e-5; chk(f"{m.group(1)} {m.group(2)} br {m.group(3)} {m.group(4)} GPU {m.group(5)}", d <= tol, d, tol, "le")
        if sec == "T3all" and m.group(3) == "0" and m.group(4) == "c128": v = float(m.group(5)); chk(f"KADD=all GPU {m.group(5)} vs -0.059696503338", abs(v + 0.059696503338) <= 1e-11, abs(v + 0.059696503338), 1e-11, "le")
        continue
    m = re.match(r"GF1 (\d+q k \d+ W \d+) br (\d+): no flips " + num + r" .*\|diff\| " + sci, line)
    if m:
        d = float(m.group(4))
        if sec == "T4neg": neg_max = max(neg_max, d); out.append(f"INFO  {sec:8s} GF1 {m.group(1)} br {m.group(2)} negated signs {m.group(3)} differs from rule D by {cv(d)}")
        else: chk(f"GF1 {m.group(1)} br {m.group(2)} {m.group(3)}", d <= 1e-12, d, 1e-12, "le")
        continue
    m = re.match(r"GF2 (\d+q k \d+ W \d+) \((\d+) flips\) br (\d+) (c128|c64): GPU " + num + r" .*\|diff\| " + sci, line)
    if m:
        d = float(m.group(6)); tol = 1e-12 if m.group(4) == "c128" else 1e-5; chk(f"GF2 {m.group(1)} flips {m.group(2)} br {m.group(3)} {m.group(4)} GPU {m.group(5)}", d <= tol, d, tol, "le")
        if sec == "T4": chk(f"GF2 {m.group(1)} br {m.group(3)} {m.group(4)} draws flips", int(m.group(2)) > 0, int(m.group(2)), 0, "gt0")
        continue
    m = re.match(r"GF3 (\d+q k \d+ W \d+) forced outside the (\w+) cone \((\d+) flips\) br (\d+): " + num + r" .*\|diff\| " + sci, line)
    if m:
        d = float(m.group(6))
        if int(m.group(3)) > 0: chk(f"GF3 {m.group(1)} {m.group(2)} flips {m.group(3)} br {m.group(4)} {m.group(5)}", d <= 1e-12, d, 1e-12, "le")
        else: out.append(f"INFO  {sec:8s} GF3 {m.group(1)} {m.group(2)} br {m.group(4)}: no cut gate outside this cone, nothing to check (|diff| {cv(d)})")
        continue
    m = re.match(r"HT1 (\d+q k \d+ W \d+) (.{18}): .*\|C4 - dense circuit\| (\S+) (\S+) (\S+)", line)
    if m:
        for j in range(3): d = float(m.group(3 + j)); chk(f"HT1 {m.group(1)} {m.group(2).strip()} br {j}", d < 1e-10, d, 1e-10, "le")
        continue
    m = re.match(r"TW1 (\d+q k \d+ W \d+) br (\d+): direct " + num + r" .*\|diff\| " + sci + r" .*engine exact chain " + num + r" \|diff\| " + sci, line)
    if m:
        for lab, g in (("frame circuit", 4), ("engine chain", 6)): d = float(m.group(g)); chk(f"TW1 {m.group(1)} br {m.group(2)} {lab} direct {m.group(3)}", d <= 1e-10, d, 1e-10, "le")
        continue
    m = re.match(r"(TW2|TW4) (\d+q k \d+ W \d+) br (\d+): .*= ([+-]\d+\.\d+) (?:standard|jackknife)", line)
    if m: z = float(m.group(4)); chk(f"{m.group(1)} {m.group(2)} br {m.group(3)} z", abs(z) <= 5, z, 5.0, "z"); continue
    m = re.match(r"TW3 (\d+q k \d+ W \d+) br (\d+) (\w+) \(W1F16 (\d).*distributed engine " + num + r" .*\|diff\| " + sci, line)
    if m:
        d = float(m.group(6)); tol = 2e-5 if m.group(4) == "1" else 1e-10; chk(f"TW3 {m.group(1)} br {m.group(2)} {m.group(3)} W1F16 {m.group(4)} engine {m.group(5)}", d <= tol, d, tol, "le"); continue
    m = re.match(r"BG norm2: relative difference " + sci, line)
    if m: d = float(m.group(1)); chk("BG norm2", d <= 1e-12, d, 1e-12, "le"); continue
    m = re.match(r"BG f16c: max difference from the original expression " + sci, line)
    if m: d = float(m.group(1)); chk("BG f16c", d == 0, d, 0.0, "eq"); continue
    m = re.match(r"BG tau target (\S+): .*relative difference " + sci, line)
    if m: d = float(m.group(2)); chk(f"BG tau {m.group(1)}", d <= 1e-6, d, 1e-6, "le"); continue
    m = re.match(r"BG draw PHASE16=(\d): .*\(expected .*?, ([+-]\d+\.\d+) sd\), all checks (\w+)", line)
    if m: z = float(m.group(2)); chk(f"BG draw PHASE16={m.group(1)} ({m.group(3)})", m.group(3) == "ok" and abs(z) <= 6, z, 6.0, "z"); continue
    m = re.match(r"M1 (\S+) generated (\w+) committed (\w+)", line)
    if m: chk(f"M1 {m.group(1)} {m.group(2)}", m.group(2) == m.group(3), m.group(2), m.group(3), "eq"); continue
    m = re.match(r"R1 (.*): max \|diff\| " + sci + r" over (\d+) values$", line)
    if m: d = float(m.group(2)); chk(f"R1 {m.group(1)} vs record ({m.group(3)} values)", d <= 1e-11, d, 1e-11, "le"); continue
    m = re.match(r"R1 (.*): identical (True|False)", line)
    if m: chk(f"R1 {m.group(1)}", m.group(2) == "True", m.group(2), "True", "eq"); continue
    m = re.match(r"WL (.*): identical (True|False)$", line)
    if m: chk(f"WL {m.group(1)}", m.group(2) == "True", m.group(2), "True", "eq"); continue
    m = re.match(r"WL (.*): max \|diff\| " + sci + r" over (\d+) values$", line)
    if m: d = float(m.group(2)); tol = 1e-10 if sec == "W5" and "resumed" not in m.group(1) else 1e-12; chk(f"WL {m.group(1)} ({m.group(3)} values)", d <= tol, d, tol, "led" if tol == 1e-10 or sec in ("F4", "F9", "B1", "G10") else "le"); continue
    if line.startswith("SKIP F6 reference") or line.startswith("SKIP F9 reference"): bad += 1; out.append(f"FAIL  {sec:8s} {line[:110]}"); continue      # the package carries the reference
    if line.startswith("SKIP F8c") and sec == "F8": skipped["F8"] = skipped.get("F8", 0) + 1; out.append(f"SKIP  {'F8c':8s} {line[5:]}"); continue
    if re.match(r"SKIP F10[bci] ", line) and sec == "F10": skipped["F10"] = skipped.get("F10", 0) + 1; out.append(f"SKIP  {line[5:9]:8s} {line[10:]}"); continue
    if line.startswith("SKIP R1"): out.append(f"SKIP  {sec:8s} {line[5:]}"); r1skip = True; continue
    m = re.match(r"RC (\d+)$", line)
    if m:
        nrc[sec] = nrc.get(sec, 0) + 1
        if m.group(1) != "0": bad += 1; out.append(f"FAIL  {sec:8s} a gate process exited with code {m.group(1)}")
        continue
    if "@@GATE_DONE@@" in line or "@@HT1_DONE@@" in line: ndone[sec] = ndone.get(sec, 0) + 1
    if GATE_LINE.match(line): bad += 1; out.append(f"FAIL  {sec:8s} unparsed gate line: {line[:110]}"); continue
    if "@@GATE_FAILED@@" in line or "@@HT1_FAILED@@" in line or "Traceback" in line: bad += 1; out.append(f"FAIL  {sec:8s} {line[:120]}")
if "T4neg" in seen: sec = "T4neg"; chk("GF1 negated signs change C4 (largest branch difference)", neg_max >= 1e-6, neg_max, 1e-6, "ge")
for s in EXPECT:
    if s not in seen: bad += 1; out.append(f"FAIL  {s:8s} section missing")
for s, k in RUNS.items():
    want = 0 if (s == "R1" and r1skip) else k
    if s in seen and nrc.get(s, 0) != want: bad += 1; out.append(f"FAIL  {s:8s} {nrc.get(s, 0)} gate processes reported an exit code, expected {want}")
for s, k in DONE.items():
    if s in seen and ndone.get(s, 0) != k: bad += 1; out.append(f"FAIL  {s:8s} {ndone.get(s, 0)} completion markers, expected {k}")
for s in EXPECT:
    if s in seen and not any(l.split()[1] == s for l in out if len(l.split()) > 1): bad += 1; out.append(f"FAIL  {s:8s} section printed no checked line")
nchk = {}
for l in out:
    if l.split()[0] in ("PASS", "FAIL") and l.split()[1] in COUNT: nchk[l.split()[1]] = nchk.get(l.split()[1], 0) + 1
if "F10" in seen and skipped.get("F10", 0) not in (0, 19): bad += 1; out.append(f"FAIL  {'F10':8s} {skipped.get('F10', 0)} SKIP lines, expected 0 (GCACHE set) or 19 (not set)")
for s, k in COUNT.items():
    want = 0 if (s == "R1" and r1skip) else k - skipped.get(s, 0)
    if s in seen and nchk.get(s, 0) != want: bad += 1; out.append(f"FAIL  {s:8s} {nchk.get(s, 0)} checked lines, expected {want}")
print("\n".join(out)); print(f"{sum(l.startswith('PASS') for l in out)} pass, {bad} fail")
if len(sys.argv) > 2: open(sys.argv[2], "w").write("\n".join(detail) + "\n")     # full-precision values
sys.exit(1 if bad else 0)
