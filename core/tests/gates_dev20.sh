#!/bin/bash
# Gates G28-G30 of the orbital engine (run by run_gates.sh in its build directory). usage: gates_dev20.sh [REF132_PTGPU]
#  G28 the results file's Wilson Vf = <f_M> equals V x Ppair (the conditional mean times the pair probability), every row
#  G29 checkpointed two-pass (CKPT=4) gives a results file identical to the stored two-pass (CKPT=0), apart from the memory row
#  G30 with every optional switch off, the stdout of three reference runs equals that of the pathtube-dev1.3.2 binary text for text:
#      Neel M_s 4x4 U=8 m=131072 (the G4 configuration), Wilson line amplitude rule 4x4 U=8 m=8192, OTOC2 protocol 2x4 two-pass
set -u; REF=${1:-}; fail=0   # REF empty: G30 is skipped (SKIP lines; run_all_gates.sh then reports a pass with skips, not ALL PASS)
REC="IPSTEP=1 EXPGCAP=1 DROPTOL_AUTO=0.01 DROPTOL=1e-10"
WIL="INIT=vbs DIMERS=2-3,4-5,6-7,8-9,10-11,14-15 VBS_UP=0 VBS_DN=12 OBS=wilson WILSON=3,4,5,6 WEVERY=3 VERB=1"
env $WIL $REC RESULTS=g28.res ./ptgpu 4 4 8 1.2 60 1 8192 32768 >/dev/null 2>&1
G28=$(python3 - <<'PY'
d = 0.0; n = 0
for l in open("g28.res"):
    if not l.startswith("wilson\t"): continue
    r = dict(x.split("=", 1) for x in l.rstrip("\n").split("\t")[1:]); x = abs(float(r["Vf"]) - float(r["V"]) * float(r["Ppair"])); n += 1
    d = d if x <= d else (x if x == x else float("inf"))             # a NaN row fails the gate instead of dropping out of max()
print("%.3e" % d if n >= 4 else "")
PY
)
if [ -n "$G28" ] && python3 -c "import sys; sys.exit(0 if $G28 <= 1e-15 else 1)"; then echo "PASS G28_Vf_equals_V_Ppair max $G28 tol 1e-15"; else echo "FAIL G28_Vf_equals_V_Ppair got '$G28'"; fail=1; fi
body() { grep -v "^#\|^memory" "$1" | md5sum | cut -c1-32; }
for K in 0 4; do env $WIL $REC SEL_W=3 SEL_TARGET=sum WTARGET=6 CKPT=$K RESULTS=g29_k$K.res ./ptgpu 4 4 8 1.2 60 1 8192 32768 >g29_k$K.out 2>&1; done
a=$(body g29_k0.res); b=$(body g29_k4.res); n=$(grep -c "^wilson" g29_k4.res); eng=$(grep -c "\[CKPT:" g29_k4.out)   # the checkpoint path must have run
if [ "$a" = "$b" ] && [ "$n" -gt 0 ] && [ "$eng" -ge 1 ] && ! grep -q "\[CKPT:" g29_k0.out; then echo "PASS G29_ckpt_two_pass_identical body md5 $a ($n wilson rows, CKPT path engaged)"; else echo "FAIL G29_ckpt_two_pass_identical $a vs $b (CKPT engaged lines $eng)"; fail=1; fi
cmp3() { local name=$1; shift; local x y; x=$(env "$@" ./ptgpu $ARGS 2>/dev/null | $FILT); y=$(env "$@" $REF $ARGS 2>/dev/null | $FILT)
  if [ -n "$x" ] && [ "$x" = "$y" ]; then echo "PASS $name ($(echo "$x" | wc -l) lines identical to 1.3.2)"; else echo "FAIL $name"; diff <(echo "$x") <(echo "$y") | head -4; fail=1; fi; }
if [ -z "$REF" ]; then echo "SKIP G30_neel_ms_vs_132 G30_wilson_vs_132 G30_otoc2_twopass_vs_132 (no 1.3.2 reference binary)"; exit $fail; fi
ARGS="4 4 8 1.2 60 1 131072 524288"; FILT="grep ^HubGPU"; cmp3 G30_neel_ms_vs_132 HOLES=center $REC
ARGS="4 4 8 1.2 60 1 8192 32768"; FILT="grep wilson.step"; cmp3 G30_wilson_vs_132 $WIL $REC
ARGS="2 4 8 2.0 200 1 1000 4000"; FILT="grep proto.k"; cmp3 G30_otoc2_twopass_vs_132 IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 PROTO=otoc2 PROTO_STRIDE=16 PROTO_KONLY=32 SEL_W=3
exit $fail
