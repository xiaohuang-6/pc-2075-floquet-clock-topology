#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TMPDIR_BUILD="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_BUILD"' EXIT

# 1. Recompile zero-dep ISO C++17 engine strictly and verify deterministic output matches data/
g++ -O2 -std=c++17 -Wall -Wextra -Wpedantic -Werror "$SCRIPT_DIR/src/floquet_clock_sim.cpp" -o "$TMPDIR_BUILD/floquet_clock_sim"
"$TMPDIR_BUILD/floquet_clock_sim" "$TMPDIR_BUILD/sim_out" >/dev/null

for f in rlbl_phase_diagram.csv rlbl_cylinder_spectrum.csv rlbl_afai_disorder.csv \
         rlbl_clock_transport.csv spt_staircase_checks.csv spt_scaling_obc_pbc.csv \
         spt_manyhand_clock.csv spt_clock_scaling.csv spt_static_ladder_order.csv \
         spt_eigenstate_order.csv sim_summary.json; do
    diff -u "$SCRIPT_DIR/data/$f" "$TMPDIR_BUILD/sim_out/$f"
done
echo "CPP17_DETERMINISTIC_REBUILD=11/11_BYTE_IDENTICAL"

# 2. Run strict Python verifier (refuses python3 -O)
python3 -B "$SCRIPT_DIR/verify.py" "$@"
