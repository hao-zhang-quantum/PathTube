#!/bin/bash
# Google's echo circuits and processor values: Zenodo record 15640503 ("Circuits for the main text of ...", Google Quantum AI,
# CC BY 4.0), one file OTOC2_circuits.zip, 41,904,704 bytes, md5 40dbe884d45bfaba7802a90993c611eb. This package does not redistribute it.
# Downloads the archive into DIR, checks its md5, and converts the pickled 40- and 65-qubit sets into JSON with rc/units/google_pickle.py,
# a restricted reader that executes nothing from the file. Progress goes to stderr; stdout is one line to source:
# usage: PY=python3 bash fetch_data.sh DIR > pt_env.sh && . ./pt_env.sh        (sets GCACHE)
set -eu
D=${1:?usage: bash fetch_data.sh DIR}; PY=${PY:-python3}; HERE=$(cd "$(dirname "$0")" && pwd); RC=$(cd "$HERE/../../rc" && pwd)
URL="https://zenodo.org/records/15640503/files/OTOC2_circuits.zip?download=1"; MD5=40dbe884d45bfaba7802a90993c611eb
mkdir -p "$D"; D=$(cd "$D" && pwd); Z=$D/OTOC2_circuits.zip
[ -s "$Z" ] || curl -fL --retry 3 -o "$Z" "$URL" >&2
got=$( (md5sum "$Z" 2>/dev/null || md5 -r "$Z") | cut -d' ' -f1 )
if [ "$got" != "$MD5" ]; then rm -f "$Z"; echo "md5 of the download is $got, expected $MD5; removed it, run again" >&2; exit 1; fi
GZIP=$Z PYTHONPATH=$RC/units "$PY" "$RC/units/google_pickle.py" "$D/gcache" >&2
printf 'export GCACHE=%q\n' "$D/gcache"
