#!/usr/bin/env bash
# Check the proofs in formal/lean and that the files the Rust tests read are
# the models' current output. `--write` regenerates those files.
set -euo pipefail

cd "$(dirname "$0")/.."
data=$PWD/crates/sekirei-core/tests/lean_vectors
cd formal/lean

if grep -rnwE 'sorry|admit|axiom|native_decide' Sekirei; then
  echo "unproved statements are not allowed" >&2
  exit 1
fi
lake build

if [ "${1:-}" = "--write" ]; then
  mkdir -p "$data"
  lake exe vectors "$data"
else
  out=$(mktemp -d)
  trap 'rm -rf "$out"' EXIT
  lake exe vectors "$out"
  diff -r "$out" "$data"
fi
