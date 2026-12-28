#!/bin/bash
# Evolves the windows behind Fig. 3 of the paper again. Finished windows are skipped, so rerun the same line to resume.
#   run_windows.sh lists       PathTube with every configuration kept: the 26 window classes of up to 12 sites, at U = 4J and 8J
#   run_windows.sh plaquette   PathTube at U = 8J: the three 4x4 windows in plaquette units, K configurations kept
#   run_windows.sh orbital     PathTube at U = 4J: the three 4x4 windows in orbital units, M determinants kept
#   run_windows.sh curves      the 5x5 and 6x6 curves from these runs, with their distance to the exact windows
#   run_windows.sh exact U     exact evolution of every window at U = 4 or 8, on CPUs; add BIG=1 for the four 4x5 windows (744 GB of memory)
# Environment: GPU (0), OUT (./windows), K (3e6), M (8.4e6), PY (python3). A trial: K=1e4 M=1e4.
# Build the two engines first with examples/hubbard_orbital.sh and examples/hubbard_plaquette.sh.
set -eu; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd); OUT=${OUT:-$PWD/windows}; PY=${PY:-python3}; K=${K:-3e6}; M=${M:-8.4e6}
MODE=${1:?lists, plaquette, orbital, curves or exact}; export CUDA_VISIBLE_DEVICES=${GPU:-0}; mkdir -p "$OUT"
number() { [ "$1" = 8.4e6 ] && echo 8388608 || $PY -c "print(int(float('$1')))"; }     # the paper's 8.4e6 is 2^23
need() { [ -x "$1" ] || { echo "$1 not found: build it with examples/$2"; exit 1; }; }
windows() { (cd "$ROOT" && $PY -c "
from lc.clusters import all_keys, classes
for a, b, h in sorted(classes([k for k in all_keys(amax=5, bmax=5) if k[:2] != (5, 5)]), key=lambda k: (k[0] * k[1], k)):
    if $1: print(a, b, h)"); }
orbital() {   # orbital U a b h kept name: one run of the orbital engine; the results file gets its final name when all steps are there
  local U=$1 a=$2 b=$3 h=$4 m=$5 name=$6; [ -e "$OUT/$name.res" ] && return; echo "$name"
  env RESULTS="$OUT/$name.part" HOLES=$h IPSTEP=1 EXPGCAP=1 NDEVERY=10 VERB=1 \
    "$ROOT/build/ptgpu" $a $b $U 1.2 120 1 $m $((4 * m)) > "$OUT/$name.log" 2>&1
  [ "$(grep -c '^step' "$OUT/$name.part")" = 120 ] || { echo "$name stopped early, see $OUT/$name.log"; exit 1; }
  mv "$OUT/$name.part" "$OUT/$name.res"; }

case $MODE in
lists)
  need "$ROOT/build/ptgpu" hubbard_orbital.sh; export DROPTOL_AUTO=0 DROPTOL=1e-14 YOSHIDA=1
  LIST=$(windows "a * b <= 12 and max(a, b) <= 4 and a * b > (h >= 0)")
  for U in 4 8; do while read -r a b h; do orbital $U $a $b $h 1000000 full_U${U}_${a}x${b}_h$h < /dev/null; done <<< "$LIST"; done;;
orbital)
  need "$ROOT/build/ptgpu" hubbard_orbital.sh; export DROPTOL_AUTO=0.01 DROPTOL=1e-10
  for w in c:10 e:7 k:15; do orbital 4 4 4 ${w#*:} $(number $M) orb_U4_${w%:*}_m$M; done;;
plaquette)
  need "$ROOT/mp/gpu/mpgpu" hubbard_plaquette.sh; export PART="0,1,4,5;2,3,6,7;8,9,12,13;10,11,14,15" DIMERS= ROT_TAU=1e-3 DUMP_EVERY=2 MERGE_PARTS=1
  for w in c:10 e:7 k:15; do name=plq_U8_${w%:*}_k$K; [ -e "$OUT/${name}_ms.tsv" ] && continue; echo "$name"
    read -r UP DN < <(cd "$ROOT" && $PY -c "from lc.clusters import occupation; print(*(','.join(map(str, s)) for s in occupation(4, 4, ${w#*:})))")
    VBS_UP=$UP VBS_DN=$DN DUMP_PREFIX="$OUT/$name" "$ROOT/mp/gpu/mpgpu" 4 4 8 $(number $K) 2 1.2 0.02 > "$OUT/$name.out" 2>&1
    $PY "$ROOT/mp/tools/measure_ms.py" 4 4 "$OUT/$name" 0.02 "$OUT/$name.part" > "$OUT/${name}_ms.log"
    mv "$OUT/$name.part" "$OUT/${name}_ms.tsv"; done;;
curves)
  $PY "$ROOT/lc/assemble.py" --exact-table "$HERE/reference/exact_windows_U{U}.tsv" --full "$OUT" --orb "$OUT" --plq "$OUT" \
    --U8 c=plq:$K,e=plq:$K,k=plq:$K --U4 c=orb:$M,e=orb:$M,k=orb:$M --save "$OUT/curves";;
exact)
  U=${2:?U}; ${CXX:-g++} -O3 -march=native -ffast-math -fopenmp -std=c++17 -DSINGLE -o "$OUT/exact_window" "$ROOT/lc/exact/exact_window.cpp"
  LIST=$(windows "a * b <= (20 if '${BIG:-0}' == '1' else 16) and a * b > (h >= 0)")
  while read -r a b h; do f=$OUT/U${U}_${a}x${b}_h$h.log; [ -e "$f" ] && continue; echo "$(basename "$f")"
    HOLE=$h "$OUT/exact_window" $a $b $U 1.2 60 > "$f.part" < /dev/null; mv "$f.part" "$f"; done <<< "$LIST";;
*) echo "unknown mode $MODE"; exit 2;;
esac
