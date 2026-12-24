#!/usr/bin/env bash
# Pack each run directory into runs_archive/<name>.tar.gz (one file per run).
# Usage: scripts/pack_runs.sh [runs_dir ...]   (default: every runs* directory)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs_archive
dirs=("$@"); [ ${#dirs[@]} -eq 0 ] && dirs=(runs runs_v*)
for d in "${dirs[@]}"; do
  [ -d "$d" ] || continue
  tar --exclude='__pycache__' --exclude='*.pyc' -czf "runs_archive/$d.tar.gz" "$d"
  echo "packed $d -> runs_archive/$d.tar.gz ($(find "$d" -type f | wc -l) files)"
done
