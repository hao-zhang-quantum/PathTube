#!/bin/bash
# One rank (one GPU) of run_node.sh. The ranks of a node work on the same value; if one of them fails, the others would wait at the
# next barrier for good, so a failing rank leaves a marker, the watchdogs of the other ranks stop their python, and after a pause all
# ranks start again under a new run id (the engine resumes from its stage files). At most 3 attempts; a refusal of the settings (exit 3)
# is not retried. Environment from run_node.sh.
export HG_RANK HG_NRANK CUDA_VISIBLE_DEVICES=$DEV GPU=0
L=$OUT/logs/rank$HG_RANK.log; echo "=== $(date) rank $HG_RANK/$HG_NRANK device $DEV circuits$CLIST" >> "$L"
rc=1
for att in 1 2 3; do
  export HG_RUN=$RUNID.$att; FM=$WORKROOT/fail_${RUNID}_a$att
  "$PY" -u "$HGD/tw_dist_k.py" "$N" "$W" >> "$L" 2>&1 & pid=$!
  ( while kill -0 $pid 2>/dev/null; do if [ -e "$FM" ]; then kill $pid 2>/dev/null; break; fi; sleep 30; done ) & wd=$!
  wait $pid; rc=$?; kill $wd 2>/dev/null; wait $wd 2>/dev/null
  [ $rc = 0 ] && break
  [ $rc = 3 ] && { touch "$FM"; echo "=== $(date) rank $HG_RANK refused its settings (code 3, see the log above)" >> "$L"; break; }
  touch "$FM"; echo "=== $(date) rank $HG_RANK attempt $att ended with code $rc; the node starts again" >> "$L"; sleep 90
done
tail -1 "$L"; exit $rc
