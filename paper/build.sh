#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

job=LATIN_manuscript
latexmk -pdf -no-shell-escape -halt-on-error -interaction=nonstopmode -file-line-error -outdir=build "$job.tex"
if grep -Ei 'undefined (references|citations)|((Citation|Reference).+undefined)' "build/$job.log"; then
  echo 'Publication contains unresolved citations or references.' >&2
  exit 1
fi
test -s "build/$job.pdf"
pdfinfo "build/$job.pdf" | grep -E '^(Title|Author|Pages):'
