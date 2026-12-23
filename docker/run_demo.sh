#!/usr/bin/env bash
# Headless replication of the DPCBF paper (ICRA 2026).
#   demo   equations, Fig. 6 scene, released example, Fig. 8 for DPCBF and C3BF (300 trials per number)
#   quick  the same with 15 trials per number of obstacles; no verdict on the rates
#   full   demo, then all other configurations of docker/dpcbf_bench.py
# OUT_DIR: where the CSV files go (default: a temporary directory). JOBS: processes (default 3).
set -uo pipefail
mode="${1:-demo}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
out="${OUT_DIR:-$(mktemp -d)}"
jobs="${JOBS:-3}"
log="$out/demo.log"
: > "$log"

step() { echo "== $1"; shift; python "$@" 2>&1 | tee -a "$log"; }

step "Equations" "$here/check_math.py"
step "Fig. 6 scene" "$here/figure6.py"
step "Released example" "$here/released_example.py"
if [ "$mode" = quick ]; then
    step "Fig. 8, 15 trials per number" "$here/dpcbf_bench.py" --trials 5 --jobs "$jobs" --out "$out/quick.csv"
    step "Summary" "$here/summary.py" "$out/quick.csv"
    echo "[demo] quick run: rates have wide intervals, no verdict"
    exit 0
fi
step "Fig. 8, 300 trials per number" "$here/dpcbf_bench.py" --jobs "$jobs" --out "$out/main.csv"
step "Summary" "$here/summary.py" --criterion --by-radius "$out/main.csv"
if [ "$mode" = full ]; then
    step "Other configurations" "$here/dpcbf_bench.py" --jobs "$jobs" --out "$out/other.csv" \
        --methods dpcbf_era,c3bf_era,c3bf_buffer,dpcbf_near10,c3bf_near10,dpcbf_default,dpcbf_printed,ma_vo,ma_vo_slow,dzone
    step "Summary" "$here/summary.py" "$out/main.csv" "$out/other.csv"
fi
passed=$(grep -cE '\] C[1-6] PASS' "$log")
echo "[demo] $passed of 6 criteria pass"
if [ "$passed" -eq 6 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; fi
