#!/bin/bash
# Gates G0-G27 of the orbital engine (39 checks; there is no G17). Run by run_gates.sh in the build directory (needs ./ptgpu, ./sectored,
# ./wsample). usage: gates_132.sh [gpu]. Exit 0 iff every gate passes. Prints the md5 of the binaries it tested.
# Each line prints the value found, the value wanted and the tolerance. M_s is the staggered magnetization per site, n_d the doublon density, V the hole-doublon Wilson line.
# G5 and G6 set YOSHIDA=1 because they test the Wilson projection to 2e-6, below the Strang dt^2 error.
set -u; G=${1:-4}; export CUDA_VISIBLE_DEVICES=$G; fail=0
echo "binary md5: $(md5sum ptgpu | cut -c1-32)  sectored md5: $(md5sum sectored | cut -c1-32)"
chk() { local name=$1 got=$2 want=$3 tol=$4
  if [ -z "$got" ]; then echo "FAIL $name (no value parsed)"; fail=1; return; fi
  if python3 -c "import sys; sys.exit(0 if abs(float('$got')-float('$want'))<=float('$tol') else 1)"; then echo "PASS $name got=$got want=$want tol=$tol"
  else echo "FAIL $name got=$got want=$want tol=$tol"; fail=1; fi; }
atleast() { local name=$1 got=$2 floor=$3
  if [ -z "$got" ]; then echo "FAIL $name (no value parsed)"; fail=1; return; fi
  if python3 -c "import sys; sys.exit(0 if float('$got')>=float('$floor') else 1)"; then echo "PASS $name got=$got floor=$floor"
  else echo "FAIL $name got=$got floor=$floor"; fail=1; fi; }
ms()  { grep -oE "^HubGPU.* ms=[-0-9.]+" | grep -oE "ms=[-0-9.]+$" | cut -d= -f2; }
z2()  { grep -oE "^HubGPU.* Z2=[0-9.]+" | grep -oE "Z2=[0-9.]+$" | cut -d= -f2; }
wv()  { grep -E "wilson step +59 M=3 " | grep -oE " V=[-0-9.]+" | cut -d= -f2; }
dgap(){ awk '/^  step 59 ms=/{for(i=1;i<=NF;i++) if($i~/^msN=/){split($i,a,"=");n=a[2]}} /^  dens step 59 /{for(i=1;i<=NF;i++) if($i~/^msD=/){split($i,b,"=");d=b[2]}} END{if(n!=""&&d!="") printf "%.7f\n", (n>d?n-d:d-n)}'; }
REC="IPSTEP=1 EXPGCAP=1 DROPTOL_AUTO=0.01 DROPTOL=1e-10"
# G0 exact reference fixture (2x2 U=8 T=2)
chk G0_sectored_2x2       "$(./sectored 2 2 8 2 50 | grep -oE 'ms=[-0-9.]+' | tail -1 | cut -d= -f2)" 0.378794 1e-6
# G1 the step without IPSTEP (Taylor series + Jacobi rotation to natural orbitals), same exact value as G0
chk G1_oldpath_F1         "$(./ptgpu 2 2 8 2 50 1 0 0 2>/dev/null | ms)" 0.378794 1e-5
# G2 IPSTEP U=0 single determinant is exact (4x4 center hole, exact 0.089384); default (Strang) splitting
chk G2_ipstep_U0_M1       "$(env HOLES=center $REC ./ptgpu 4 4 0 1.2 60 1 1 4 2>/dev/null | ms)" 0.089384 1e-4
# G3y Yoshida untruncated 2x4 U=8 (exact 0.500773; measured dt^4 error 1e-5 at nstep 60)
chk G3y_yoshida_2x4_full  "$(env IPSTEP=1 YOSHIDA=1 ./ptgpu 2 4 8 1.2 60 1 100000 400000 2>/dev/null | ms)" 0.500773 3e-5
# G3s Strang untruncated 2x4 U=8, nstep 120 (measured dt^2 error 3.5e-4; nstep 30/60/120 errors 5.6e-3/1.4e-3/3.5e-4)
chk G3s_strang_2x4_full   "$(env IPSTEP=1 ./ptgpu 2 4 8 1.2 120 1 100000 400000 2>/dev/null | ms)" 0.500773 5e-4
# G4 fixed-number regression, production switches (Strang), 4x4 U=8 m=131072: value 0.285667 at t=1.2 (exact 0.294636)
chk G4_regress_4x4_m131k  "$(env HOLES=center $REC ./ptgpu 4 4 8 1.2 60 1 131072 524288 2>/dev/null | ms)" 0.285667 1e-4
# G5 Wilson line, singlet init, untruncated 4x2 vs exact (sectored); Yoshida so the projection is tested at 2e-6
chk G5_wilson_vbs_4x2     "$(env INIT=vbs DIMERS=0-4,3-7,5-6 OBS=wilson WILSON=3 IPSTEP=1 YOSHIDA=1 EXPGCAP=1 DROPTOL=1e-14 VERB=1 ./ptgpu 4 2 8 1.2 60 1 1000000 4000000 2>/dev/null | wv)" -0.03846025 2e-6
# G6 Wilson line, asymmetric sector (Neel + 1 hole, 4 up / 3 down), untruncated 4x2 vs exact
chk G6_wilson_asym_4x2    "$(env HOLES=1 OBS=wilson WILSON=3 IPSTEP=1 YOSHIDA=1 EXPGCAP=1 DROPTOL=1e-14 VERB=1 ./ptgpu 4 2 8 1.2 60 1 1000000 4000000 2>/dev/null | wv)" -0.03264232 2e-6
# G7 norm retention under heavy truncation: 3x4 U=8 m=1e4 (1.4% of the space), nstep 60.
# Strang keeps 0.896, Yoshida 0.809; the floor 0.85 separates them
atleast G7_norm_3x4_m10k      "$(env HOLES=center $REC VERB=1 ./ptgpu 3 4 8 1.2 60 1 10000 40000 2>/dev/null | z2)" 0.85
# G8 SITEDENS: M_s rebuilt from printed site densities equals msN (4x4 U=8 m=4096)
chk G8_sitedens_consistency "$(env HOLES=center $REC VERB=1 SITEDENS=59 ./ptgpu 4 4 8 1.2 60 1 4096 16384 2>/dev/null | dgap)" 0 2e-6
# ---------------- two-pass selection and protocols ----------------
pv()  { grep -E "proto k=.* t=$1 " | sed -E 's/.*R_amp=([^ ]+) .*/\1/'; }   # protocol readout at scan time t (pass 0); only
                                                                               # the "proto k" line (the "renorm k" line also carries t=)
WIL="INIT=vbs DIMERS=2-3,4-5,6-7,8-9,10-11,14-15 VBS_UP=0 VBS_DN=12 OBS=wilson WILSON=3,4,5,6 WEVERY=3 VERB=1"
AMPW=$(env $WIL $REC ./ptgpu 4 4 8 1.2 60 1 8192 32768 2>/dev/null | wv)
# G9 lattice two-pass replay: the selection rule with w -> 0 reproduces amplitude selection
chk G9_twopass_w0_equals_amp "$(env $WIL $REC SEL_W=1e-9 ./ptgpu 4 4 8 1.2 60 1 8192 32768 2>/dev/null | wv)" "$AMPW" 1e-7
# G10 adjoint identity: untruncated 2x4 U=8, Re<chi_k|psi_k> = <O(T)> at every step k (spread over the 60 steps)
chk G10_adjoint_identity_2x4 "$(env IPSTEP=1 SEL_W=1 SEL_CHECK=1 ./ptgpu 2 4 8 1.2 60 1 100000 400000 2>/dev/null | awk '/selcheck/{split($6,a,"=");v=a[2]+0;if(n==0||v<lo)lo=v;if(n==0||v>hi)hi=v;n++} END{if(n>0)printf "%.10f\n",hi-lo}')" 0 1e-7
# G11/G12 protocols untruncated (2x4 sector dim 4900 < M) vs exact diagonalization at t=2; dt=0.01, Strang dt^2 error
PRO="IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 PROTO_STRIDE=200"
chk G11_otoc_full_vs_ED  "$(env $PRO PROTO=otoc  ./ptgpu 2 4 8 2.0 200 1 8192 1000000 2>/dev/null | pv 2.0000)" 0.088940 3e-5
chk G12_otoc2_full_vs_ED "$(env $PRO PROTO=otoc2 ./ptgpu 2 4 8 2.0 200 1 8192 1000000 2>/dev/null | pv 2.0000)" 0.668000 5e-4
# G13 protocol replay: pass 1 with the recorded frames and the pass-0 score (SEL_GATE=nochi) is bit-identical to pass 0
chk G13_protocol_replay_mismatches "$(env IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 PROTO=otoc PROTO_STRIDE=25 SEL_W=3 SEL_GATE=nochi ./ptgpu 2 4 8 2.0 100 1 1000 4000 2>/dev/null | sed -nE 's/.*R_amp=([^ ]+) R_sel=([^ ]+)/\1 \2/p' | awk '$1!=$2{n++} END{print n+0}')" 0 0
# G14 energy channel (experimental, off by default): w_E -> 0 reproduces amplitude selection
chk G14_energy_channel_wE0 "$(env $WIL $REC SEL_WE=1e-9 ./ptgpu 4 4 8 1.2 60 1 8192 32768 2>/dev/null | wv)" "$AMPW" 1e-7
# ---------------- realignment guard ----------------
# G15 singlet state at U = 0 (degenerate occupations; without the norm guard the norm grew by 1e14): exact Wilson line at t=1.2,
#     V(3) = -0.01626968, and Z2 = 1
G15LOG=$(env $WIL $REC ./ptgpu 4 4 0 1.2 60 1 131072 524288 2>&1)
chk G15_vbs_U0_wilson_exact "$(echo "$G15LOG" | wv)" -0.01626968 2e-6
chk G15_vbs_U0_norm "$(echo "$G15LOG" | z2)" 1.0 1e-6
# G16 the guard is inert on a non-degenerate state (the G4 configuration): no realignment rejected
chk G16_guard_inert_neel_U8 "$(env HOLES=center $REC ./ptgpu 4 4 8 1.2 60 1 131072 524288 2>&1 >/dev/null | grep -o 'rejected by the norm guard: [0-9]*' | grep -o '[0-9]*$')" 0 0
# ---------------- protocol guard, results file, parser, memory check, 5x5, determinism, sampler ----------------
resv() { awk -F'\t' -v k="$1" -v s="$2" '$1=="step"{ok=0; for(i=2;i<=NF;i++) if($i=="step="s) ok=1; if(ok) for(i=2;i<=NF;i++){split($i,a,"="); if(a[1]==k) print a[2]}}' "$3"; }
# G18 realignment guard on the protocol path: inert on OTOC2 (no rejection) and the fixed number at t=0.32 (R_sel)
G18LOG=$(env IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 PROTO=otoc2 PROTO_STRIDE=16 PROTO_KONLY=32 SEL_W=3 ./ptgpu 2 4 8 2.0 200 1 1000 4000 2>&1)
chk G18_protocol_guard_inert "$(echo "$G18LOG" | grep -o 'rejected by the norm guard: [0-9]*' | grep -o '[0-9]*$')" 0 0
chk G18_protocol_otoc2_t032 "$(echo "$G18LOG" | grep 'proto k' | sed -E 's/.*R_sel=([^ ]+).*/\1/')" 0.8365930399 1e-8
# G19 full-precision results file: 4x4 U=0 m=1 nstep 120, M_s against the single-particle exact value (t=0.01, t=1.2) and
#     the stdout 6-digit line equal to the rounded file value
env HOLES=center $REC NDEVERY=1 VERB=1 RESULTS=g19.res ./ptgpu 4 4 0 1.2 120 1 1 4 > g19.log 2>/dev/null
chk G19_results_ms_t001 "$(resv msN 0 g19.res)" 0.93695012248621201 1e-12
chk G19_results_ms_t12  "$(resv msN 119 g19.res)" 0.089384172745422805 1e-12
chk G19_stdout_equals_rounded_file "$(python3 -c "print(abs(round(float('$(resv msN 119 g19.res)'),6) - float('$(grep 'step 119' g19.log | grep -oE 'msN=[-0-9.]+' | cut -d= -f2)')))")" 0 0
# G20 measurement threshold: doublon density with the production DROPTOL_AUTO equals the single-particle exact value
chk G20_nd_t001 "$(resv ndN 0 g19.res)" 0.00024986962421990499 1e-12
chk G20_nd_t12  "$(resv ndN 119 g19.res)" 0.21465802541342857 1e-12
# G21 protocol adjoint identity (untruncated, M above the sector dimension 4900): every stage boundary, both presets
for P in otoc otoc2; do
  chk G21_adjoint_identity_$P "$(env IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 PROTO=$P PROTO_KONLY=32 SEL_W=3 PROTO_ADJCHECK=1 ./ptgpu 2 4 8 2.0 200 1 20000 80000 2>&1 >/dev/null | awk '/adjcheck/{d=$NF; if(d<0)d=-d; if(d>m)m=d} END{printf "%.3e\n", m+0}')" 0 1e-9
done
# G22 strict protocol parsing: an empty site and a duration that is not a whole number of dt stop the run (exit 2)
env IPSTEP=1 PROTO_SPEC="Sz@ > E(t) > Sz@0 > E(-t) ; norm" ./ptgpu 2 4 8 2.0 200 1 100 400 >/dev/null 2>&1; chk G22_parse_empty_site_exit $? 2 0
env IPSTEP=1 PROTO_SPEC="Sz@2 > E(0.015) > Sz@0 ; norm" PROTO_KONLY=16 ./ptgpu 2 4 8 2.0 200 1 100 400 >/dev/null 2>&1; chk G22_parse_duration_exit $? 2 0
# G23 host-memory guard: an estimate above MEMFRAC x MemAvailable stops the two-pass run before it starts (exit 3)
env IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 MEMFRAC=1e-9 PROTO=otoc2 PROTO_KONLY=16 SEL_W=3 ./ptgpu 2 4 8 2.0 200 1 1000 4000 >/dev/null 2>&1; chk G23_memory_guard_exit $? 3 0
# G24 5x5 device singlet state with two holes (11 singlets, one unpaired up spin): accepted (11 singlets + 1 up, 2048 dets) and, at U=0, exact in the
#     co-moving frame, so M_s at t=1.2 agrees between m=65536 and m=262144 and Z2 = 1. (The Wilson line is not available on 5x5:
#     wilson_proj.cuh projects densely onto the site basis, C(25,12) x C(25,11) ~ 2e13 amplitudes; it stops with exit 2; use wsample.)
W5="INIT=vbs DIMERS=1-2,3-4,5-6,8-9,10-11,12-13,14-19,15-16,17-18,20-21,23-24 VBS_UP=0 VERB=1"
G24A=$(env $W5 $REC ./ptgpu 5 5 0 1.2 60 1 65536 262144 2>&1); G24B=$(env $W5 $REC ./ptgpu 5 5 0 1.2 60 1 262144 1048576 2>&1)
chk G24_init_5x5_dets "$(echo "$G24A" | grep -oE 'INIT vbs: 11 singlets \+ 1 up \+ 0 dn singles, [0-9]+ dets' | grep -oE '[0-9]+ dets' | cut -d' ' -f1)" 2048 0
chk G24_5x5_U0_ms_m_independent "$(echo "$G24A" | ms)" "$(echo "$G24B" | ms)" 1e-7
chk G24_5x5_U0_norm "$(echo "$G24A" | z2)" 1.0 1e-6
env $W5 OBS=wilson WILSON=3 $REC ./ptgpu 5 5 0 1.2 60 1 4096 16384 >/dev/null 2>&1; chk G24_5x5_wilson_refuses_cleanly $? 2 0
# G25 determinism (fixed-point rdm1, block-ordered Wilson sums, stable trim sort): reruns give bit-identical results rows
body() { grep -v "^#\|^memory" "$1" | md5sum | cut -c1-32; }   # the memory row records MemAvailable (environment)
mm=0
for r in a b; do env $WIL $REC RESULTS=g25_amp_$r.res ./ptgpu 4 4 8 1.2 60 1 8192 32768 >/dev/null 2>&1
                 env $WIL $REC SEL_W=3 SEL_TARGET=sum WTARGET=6 RESULTS=g25_w3_$r.res ./ptgpu 4 4 8 1.2 60 1 8192 32768 >/dev/null 2>&1
                 env IPSTEP=1 EXPGCAP=1 DROPTOL=1e-12 PROTO=otoc2 PROTO_KONLY=128 SEL_W=3 RESULTS=g25_p_$r.res ./ptgpu 2 4 8 2.0 200 1 1000 4000 >/dev/null 2>&1; done
for k in amp w3 p; do [ "$(body g25_${k}_a.res)" = "$(body g25_${k}_b.res)" ] || mm=$((mm+1)); done
chk G25_rerun_bit_identical_mismatches $mm 0 0
# G26 site-basis sampler (wsample) against the dense projection on the same state: 4x4 U=8 m=8192, dump at step 59;
#     V, Vlin, Ppair for M=3..6 (12 numbers), max |z| < 3.5 (fixed seed: the gate itself is reproducible)
env $WIL $REC DUMPSTATE=59 DUMPPREFIX=g26 RESULTS=g26_dense.res ./ptgpu 4 4 8 1.2 60 1 8192 32768 >/dev/null 2>&1
CHAINS=1024 BURN=2000 ROUNDS=20000 THIN=4 SEED=1 RESULTS=g26_ws.res ./wsample g26_step59.ptst 3,4,5,6 > g26_ws.log 2>&1
G26Z=$(python3 - <<'PY'
def rows(fn, kind):
    out = {}
    for l in open(fn):
        if not l.startswith(kind + "\t"): continue
        d = dict(x.split("=", 1) for x in l.rstrip("\n").split("\t")[1:]); 
        if d.get("step") == "59": out[int(d["M"])] = d
    return out
D, S = rows("g26_dense.res", "wilson"), rows("g26_ws.res", "wilson")
z = [abs(float(S[M][k]) - float(D[M][k])) / float(S[M][k + "_err"]) for M in (3, 4, 5, 6) for k in ("V", "Vlin", "Ppair")]
print("%.3f" % max(z) if len(z) == 12 else "")
PY
)
chk G26_wsample_vs_dense_max_z "$G26Z" 0 3.5
# G27 dump format: the sampler reads the dump back with unit norm and the det count of the results row
chk G27_dump_norm "$(grep -oE 'norm2 [0-9.]+' g26_ws.log | cut -d' ' -f2)" 1.0 1e-12
chk G27_dump_count "$(grep -oE ' n=[0-9]+ ' g26_ws.log | head -1 | grep -oE '[0-9]+')" "$(awk -F'\t' '$1=="dump"{for(i=2;i<=NF;i++) if($i ~ /^n=/) print substr($i,3)}' g26_dense.res)" 0
[ $fail -eq 0 ] && echo "ALL GATES PASS" || echo "GATES FAILED"; exit $fail
