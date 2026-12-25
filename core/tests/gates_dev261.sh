#!/bin/bash
# Gates G31-G34 of the orbital engine: protocol path (run by run_gates.sh in its build directory, GPU from CUDA_VISIBLE_DEVICES):
#  G31 renormalized readout = raw readout when nothing is truncated (M above the 2x4 sector dimension 4900): both presets, both passes, 1e-9
#  G32 Yoshida protocol adjoint identity (YOSHIDA=1, untruncated): sum_b Re<chi_b|A_b> = R at every stage boundary, both presets
#  G33 Yoshida protocol, untruncated, dt = 0.04, against the exact sector values at t = 2 (as G11 / G12, which use Strang dt = 0.01)
#  G34 Yoshida two-pass reruns give bit-identical "proto" results rows (truncated, M = 100, the production switches)
set -u; fail=0
chk() { local name=$1 got=$2 want=$3 tol=$4
  if [ -z "$got" ]; then echo "FAIL $name (no value parsed)"; fail=1; return; fi
  if python3 -c "import sys; sys.exit(0 if abs(float('$got')-float('$want'))<=float('$tol') else 1)"; then echo "PASS $name got=$got want=$want tol=$tol"
  else echo "FAIL $name got=$got want=$want tol=$tol"; fail=1; fi; }
PRO="IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 SEL_W=3"
# G31: one scan point (t = 2), Strang dt = 0.01; all four readouts from the full-precision results row; a NaN or a missing value fails.
# Tolerance 1e-9: exp(G) is applied by Taylor and is unitary to ~1e-13 per step, and z_b collects that drift (1.9e-11 measured untruncated)
for P in otoc otoc2; do
  env $PRO PROTO=$P PROTO_STRIDE=200 RESULTS=g31_$P.res ./ptgpu 2 4 8 2.0 200 1 8192 32768 >/dev/null 2>&1
  d=$(python3 - g31_$P.res <<'PY'
import math, sys
rows = [l.split("\t") for l in open(sys.argv[1]) if l.startswith("proto\t")]
if len(rows) != 1: print(""); sys.exit()
f = dict(x.split("=", 1) for x in rows[0][1:])
v = [float(f.get(k, "nan")) for k in ("R_amp", "R_sel", "R_amp_n", "R_sel_n")]
print("nan" if any(math.isnan(x) for x in v) else max(abs(v[0] - v[2]), abs(v[1] - v[3])))
PY
)
  chk G31_renorm_equals_raw_untruncated_$P "$d" 0 1e-9
done
# G32: largest |diff| over the adjcheck lines; no adjcheck line, fewer than two stages, or a non-finite diff fails
for P in otoc otoc2; do
  d=$(env $PRO YOSHIDA=1 PROTO=$P PROTO_KONLY=20 PROTO_STRIDE=4 PROTO_ADJCHECK=1 ./ptgpu 2 4 8 2.0 50 1 20000 80000 2>&1 >/dev/null | python3 -c '
import math, re, sys
d = [float(m.group(1)) for m in re.finditer(r"adjcheck k=\d+ stage \d+: .* diff (\S+)", sys.stdin.read())]
print("" if len(d) < 2 else ("nan" if any(not math.isfinite(x) for x in d) else "%.3e" % max(abs(x) for x in d)))')
  chk G32_yoshida_adjoint_identity_$P "$d" 0 1e-10
done
# G33 (exact sector values of G11 / G12; OTOC tolerance as G11; measured |Yoshida dt 0.04 - exact| 2.3e-5 (OTOC), 1.7e-5 (OTOC^2) at t = 2)
pv2() { grep -oE "proto k=.* t=2.0000 R_amp=[-0-9.]+" | grep -oE "R_amp=[-0-9.]+$" | cut -d= -f2; }
chk G33_yoshida_dt004_otoc_vs_ED  "$(env $PRO YOSHIDA=1 PROTO=otoc  PROTO_STRIDE=50 ./ptgpu 2 4 8 2.0 50 1 8192 32768 2>/dev/null | pv2)" 0.088940 3e-5
chk G33_yoshida_dt004_otoc2_vs_ED "$(env $PRO YOSHIDA=1 PROTO=otoc2 PROTO_STRIDE=50 ./ptgpu 2 4 8 2.0 50 1 8192 32768 2>/dev/null | pv2)" 0.668000 1e-4
# G34
for r in 1 2; do env $PRO YOSHIDA=1 PROTO=otoc2 PROTO_KONLY=32 PROTO_STRIDE=4 RESULTS=g34_$r.res ./ptgpu 2 4 8 2.0 50 1 100 400 >/dev/null 2>&1; done
mm=$(diff <(grep "^proto" g34_1.res) <(grep "^proto" g34_2.res) | grep -c "^[<>]"); n=$(grep -c "^proto" g34_1.res)
if [ "$mm" -eq 0 ] && [ "$n" -gt 0 ]; then echo "PASS G34_yoshida_rerun_bit_identical ($n rows)"; else echo "FAIL G34_yoshida_rerun_bit_identical ($mm differing lines, $n rows)"; fail=1; fi
exit $fail
