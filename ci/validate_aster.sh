#!/usr/bin/env bash
# Run code_aster in Simvia's official image; use the Python stack for comparisons.
set -euo pipefail
case "${1:-}" in perzyna|gtn) law="$1";; *) echo "usage: $0 perzyna|gtn OUT" >&2; exit 64;; esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
out="$(realpath -m "${2:?provide output directory}")"
case "$out" in "$ROOT"/*) ;; *) echo "Output must be inside the repository" >&2; exit 64;; esac
fresh="$out/latin"
work="$out/code_aster"
test -f "$fresh/run.json"
mkdir -p "$work"
cp "$ROOT/validation/$law/"* "$work/"
rel="/work/${work#"$ROOT"/}"
fresh_rel="/work/${fresh#"$ROOT"/}"
py_image="${LATIN_CI_IMAGE:-latinfe-ci}"
aster_image="simvia/code_aster:18.1.0@sha256:4629a21a109309bb97fbdc27d750445cc869e151e2e2ed6290f69539614e4435"
args=(--rm --platform linux/amd64 --user "$(id -u):$(id -g)" -v "$ROOT:/work" -w "$rel")
docker run "${args[@]}" "$py_image" prepare.py
docker run "${args[@]}" --entrypoint /bin/bash -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/cache "$aster_image" ./reproduce.sh |& tee "$work/runtime.log"
docker run "${args[@]}" "$py_image" check.py
cp "$work/comparison.json" "$work/comparison_archive.json"
if [ "$law" = perzyna ]; then
    docker run "${args[@]}" "$py_image" check.py --fresh "$fresh_rel/fresh_perzyna.npz"
else
    docker run "${args[@]}" "$py_image" check.py --fresh "$fresh_rel"
fi
cp "$work/comparison.json" "$work/comparison_fresh.json"
