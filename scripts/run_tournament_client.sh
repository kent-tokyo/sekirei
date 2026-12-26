#!/usr/bin/env bash
# Run sekirei-csa for a tournament (WCSC settings) and restart it whenever it
# exits, so that an interrupted game can be resumed at once.
#
#   CSA_PASSWORD=... scripts/run_tournament_client.sh OUTPUT_DIR \
#     --server HOST --port 4081 --user NAME --weights EVAL.bin \
#     --threads 4 --hash 1024
#
# Every option after OUTPUT_DIR goes to sekirei-csa and may override the
# settings below. Records, the run manifest and the log go to OUTPUT_DIR.
# SEKIREI_CSA selects another binary. Stop with Ctrl-C between games.
#
# The --weights file is checked against a SHA-256 before the client starts, so
# a wrong or damaged net is never played. The default is the recommended
# weight; set WEIGHTS_SHA256 to play another one.
set -u

if [ $# -lt 1 ] || [ "${1#-}" != "$1" ]; then
  sed -n '2,16s/^# \{0,1\}//p' "$0" >&2
  exit 2
fi
out=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
binary=${SEKIREI_CSA:-$root/target/release/sekirei-csa}
[ -x "$binary" ] || { echo "not executable: $binary" >&2; exit 2; }
mkdir -p "$out/records" || exit 2

# nn_r8, the recommended weight (see scripts/install_default_weights.sh).
expected=${WEIGHTS_SHA256:-7fec7bc92b3d11c05f57468f544c959ed0feda0d6ecb7fb8c2dc615aa173f98b}
weights=
previous=
for arg in "$@"; do
  [ "$previous" != --weights ] || weights=$arg
  previous=$arg
done
[ -f "$weights" ] || { echo "--weights must name an existing file: ${weights:-(missing)}" >&2; exit 2; }
if command -v sha256sum >/dev/null 2>&1; then
  actual=$(sha256sum < "$weights")
else
  actual=$(shasum -a 256 < "$weights")
fi
actual=${actual%% *}
if [ "$actual" != "$expected" ]; then
  echo "weight SHA-256 mismatch: $weights is $actual, expected $expected" >&2
  exit 2
fi
echo "[run] weights $weights sha256 $actual" | tee -a "$out/client.log" >&2

stop=0
child=
trap 'stop=1; [ -z "$child" ] || kill "$child" 2>/dev/null' INT TERM
run=0
while [ "$stop" -eq 0 ]; do
  run=$((run + 1))
  "$binary" --protocol csa --eval nnue --fv-scale 24 \
    --entering-king-rule csa27 --loop --record-failure continue \
    --password "${CSA_PASSWORD:?set CSA_PASSWORD}" \
    --record-dir "$out/records" \
    --run-manifest "$out/run-manifest-$(date +%Y%m%d-%H%M%S)-$run.json" \
    "$@" 2> >(tee -a "$out/client.log" >&2) &
  child=$!
  wait "$child"
  status=$?
  [ "$stop" -eq 0 ] || break
  # 0: --max-games reached. 2, 64: the weight file or the options are wrong.
  if [ "$status" -eq 0 ] || [ "$status" -eq 2 ] || [ "$status" -eq 64 ]; then
    exit "$status"
  fi
  echo "[run] sekirei-csa exited with $status; restarting" | tee -a "$out/client.log" >&2
  sleep 1
done
