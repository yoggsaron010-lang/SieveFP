#!/usr/bin/env bash
# Matched-layout timing kit. Run inside a fresh extraction.
# The caller controls the SSH session and host lifetime.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
case "${1:-}" in
  prepare|run|verify) ;;
  *) echo 'usage: bash start.sh {prepare|run|verify}'; exit 2 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
export SIEVE_LOCK="$HOME/.sievefp-tpds-timing.lock"
exec 9>"$HOME/.sievefp-tpds-session.lock"
flock -n 9 || { echo 'Another SieveFP session is active'; exit 1; }
if [[ $1 == prepare ]]; then
  for tool in python3 tar zstd sha256sum lscpu; do command -v "$tool" >/dev/null; done
  python3 -c 'import sys; assert sys.version_info >= (3,10)'
  if [[ -z "${CXX:-}" ]]; then
    if command -v clang++ >/dev/null 2>&1; then export CXX=clang++; else export CXX=g++; fi
  fi
  command -v "$CXX"
  if ! command -v cargo >/dev/null 2>&1; then
    echo 'cargo not found: Rust >= 1.87 is required to build the vendored Pcodec worker' >&2
    exit 1
  fi
  (cd .. && sha256sum -c SHA256SUMS)
  python3 -B -c 'from compile import integrity;integrity()'
  if [[ ! -e data ]]; then
    incoming=$(mktemp -d .arrays.XXXXXX)
    tar --zstd -xf ../tpds_7datasets.tar.zst --no-same-owner --no-same-permissions -C "$incoming"
    mv "$incoming/data" data
    rmdir "$incoming"
  fi
  python3 -B -c 'from run import *;datasets(False,ROOT.parent/"tpds_7datasets.tar.zst",ROOT)'
  if [[ ! -e bin/build.json ]]; then python3 -B compile.py; fi
  python3 -B run.py --smoke
  python3 -B report.py smoke
  echo 'Smoke complete. Inspect output, CPU quota, memory and affinity before run.'
  exit 0
fi
if [[ $1 == run ]]; then
  python3 -B report.py smoke
  python3 -B run.py
fi
python3 -B report.py out
if [[ $1 == run ]]; then
  if [[ ! -e ../sievefp_matched_results.tar.gz ]]; then
    tar -czf ../sievefp_matched_results.tar.gz.partial out smoke manifest.json inputs.json \
      bin/build.json report.py README.md start.sh compile.py run.py bench_worker.cpp \
      review/matched/plan.cpp pco_bench/Cargo.toml pco_bench/Cargo.lock \
      pco_bench/.cargo pco_bench/src pco_bench/vendor
    mv ../sievefp_matched_results.tar.gz.partial ../sievefp_matched_results.tar.gz
  fi
  (cd .. && sha256sum sievefp_matched_results.tar.gz > sievefp_matched_results.tar.gz.sha256)
fi
