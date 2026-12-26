#!/usr/bin/env bash
# Model-check formal/tla with TLC.
#
# A `Model.cfg` must pass. A `Model.<name>.cfg` is a counterexample run: it
# must fail on the invariant named in EXPECTED, which shows that the model can
# see that defect.
set -euo pipefail

cd "$(dirname "$0")/.."
VERSION=1.7.4
SHA256=936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88
WORK=${TLA_WORK_DIR:-target/tla}
JAR=$WORK/tla2tools-$VERSION.jar

mkdir -p "$WORK"
if [ ! -f "$JAR" ]; then
  curl -fsSL -o "$JAR" \
    "https://github.com/tlaplus/tlaplus/releases/download/v$VERSION/tla2tools.jar"
fi
echo "$SHA256  $JAR" | sha256sum -c - >/dev/null

declare -A EXPECTED=(
  [CsaLink.noprobe]=NeverFlags
  [CsaLink.noresume]=NeverForfeits
  [CsaSession.echolf]=NoMisread
  [CsaSession.headerlf]=NoMisread
  [LazySmpAbort.bug]=NoStaleStop
  [UsiSession.gameover]=GameOverStopsSearch
  [UsiSession.nogen]=NothingEarlyOrStale
)

status=0
for cfg in formal/tla/*.cfg; do
  name=$(basename "$cfg" .cfg)
  log=$WORK/$name.log
  set +e
  (cd formal/tla && java -XX:+UseParallelGC -cp "../../$JAR" tlc2.TLC \
    -metadir "../../$WORK/states/$name" -config "$name.cfg" -workers auto \
    "${name%%.*}") >"$log" 2>&1
  code=$?
  set -e
  expected=${EXPECTED[$name]:-}
  if [ -z "$expected" ] && [ $code -eq 0 ]; then
    echo "ok   $name"
  elif [ -n "$expected" ] && grep -q "Invariant $expected is violated" "$log"; then
    echo "ok   $name (counterexample for $expected)"
  else
    echo "FAIL $name (exit $code)"
    cat "$log"
    status=1
  fi
  rm -rf "$WORK/states/$name"
done
exit $status
