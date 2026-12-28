#!/usr/bin/env bash
# Checks the AnTT proofs in verification/rattle with the pinned AnTT.
#
#   scripts/check_antt_proofs.sh           # check proofs and test vectors
#   scripts/check_antt_proofs.sh --write   # regenerate the test vectors
#
# Needs x86-64 Linux, git, rustup and a C compiler. The first run clones and
# builds AnTT (about 20 minutes, 8 GiB of memory). ANTT_HOME chooses where.
set -euo pipefail

readonly RATTLE_REPO=https://github.com/anthropics/rattle.git
readonly RATTLE_COMMIT=3237c1496bb7566637d2bacf51c67d8c984d4e56
readonly ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly MODEL="$ROOT/verification/rattle"
readonly ANTT_HOME="${ANTT_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/sekirei-antt/$RATTLE_COMMIT}"
readonly ANTT="$ANTT_HOME/antt"

if [ ! -d "$ANTT" ]; then
  git init -q "$ANTT_HOME"
  git -C "$ANTT_HOME" sparse-checkout set antt
  git -C "$ANTT_HOME" fetch -q --depth 1 --filter=blob:none "$RATTLE_REPO" "$RATTLE_COMMIT"
  git -C "$ANTT_HOME" -c advice.detachedHead=false checkout -q FETCH_HEAD
fi
(cd "$ANTT" && cargo build --release -p antt)

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cp -r "$MODEL/src" "$work/src"
cat >"$work/antt-project.json" <<JSON
{
  "name": "sekirei",
  "mounts": { "std": "$ANTT/lib", "native": "$ANTT/lib/native" },
  "native-extensions": ["nat"]
}
JSON

cd "$work"
# Exit status 0 means no hole, no error and no unlisted axiom.
"$ANTT/target/release/antt" check --no-cache src
"$ANTT/target/release/antt" nf --no-cache src/Vectors.antt vectors |
  grep -oE '[0-9]+' >"$work/hand.txt"

if [ "${1:-}" = "--write" ]; then
  cp "$work/hand.txt" "$MODEL/vectors/hand.txt"
else
  diff -u "$MODEL/vectors/hand.txt" "$work/hand.txt"
fi
