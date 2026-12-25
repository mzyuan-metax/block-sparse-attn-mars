#!/usr/bin/env bash
# One-click functional test runner for block-sparse-attn-mars.
#
# Usage:
#   bash mars/tests/run_all.sh                 # full run (upstream repro + mars suites)
#   bash mars/tests/run_all.sh --quick         # skip the upstream 432/288 repro grids
#   CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh
#
# What it does:
#   1. exports the runtime environment (HPCC_PATH before torch import,
#      LD_LIBRARY_PATH incl. htgpu_llvm/lib for libhtomp.so);
#   2. takes the shared GPU lock when present (machine-specific, skipped
#      elsewhere) — flock wraps a re-exec that preserves all arguments;
#   3. reproduces the upstream correctness suites (fwd 432 / fwdbwd 288
#      subset grids, the recorded real-card conclusions);
#   4. runs the mars/tests suites (API surface / numerics / backward /
#      dropout);
#   5. prints a SUMMARY and exits non-zero on any failure.
#
# Requirements: a Mars GPU visible via CUDA_VISIBLE_DEVICES, the installed
# block_sparse_attn wheel, and pytest in the active Python environment.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

# --- runner reproducibility gate: verify the relative-path derivation ---
if [[ ! -f "$REPO_ROOT/setup.py" || ! -d "$REPO_ROOT/block_sparse_attn" ]]; then
    echo "ERROR: derived repo root '$REPO_ROOT' does not contain setup.py + block_sparse_attn/." >&2
    echo "       mars/tests must live at <repo>/mars/tests — do not add extra '..' levels." >&2
    exit 2
fi

# --- environment (HPCC_PATH must precede any torch import) ---
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-3}"

# --- shared GPU lock (only on machines that have the lock file) ---
LOCK_FILE="${BSA_GPU_LOCK:-/home/test/.gpu-test.lock}"
if [[ -z "${BSA_LOCK_HELD:-}" && -e "$LOCK_FILE" ]]; then
    export BSA_LOCK_HELD=1
    exec flock -w "${BSA_LOCK_TIMEOUT:-7200}" "$LOCK_FILE" bash "$0" "$@"
fi

PY="${PYTHON:-python3}"
if ! "$PY" -c "import pytest" >/dev/null 2>&1; then
    echo "ERROR: pytest not available for '$PY'. Activate the project venv first" >&2
    echo "       (e.g. source /home/test/fa-venv/bin/activate) or set PYTHON=..." >&2
    exit 2
fi

QUICK=0
[[ "${1:-}" == "--quick" ]] && QUICK=1

cd "$REPO_ROOT" || exit 2
LOGDIR="$REPO_ROOT/mars/reports/logs"
mkdir -p "$LOGDIR"
STAMP="$(date +%Y%m%d-%H%M%S)"

declare -a SUITE_NAMES=() SUITE_RCS=() SUITE_DETAILS=()
run_suite() {
    local name="$1"; shift
    local log="$LOGDIR/${name}-${STAMP}.log"
    echo "=============================================================="
    echo "RUN  $name"
    echo "CMD  $*"
    echo "LOG  $log"
    "$@" > "$log" 2>&1
    local rc=$?
    local summary
    summary="$(grep -E "passed|failed|error|no tests ran" "$log" | tail -1)"
    echo "RESULT rc=$rc | $summary"
    SUITE_NAMES+=("$name"); SUITE_RCS+=("$rc"); SUITE_DETAILS+=("$summary")
}

# --- step 1: upstream correctness suite repro (recorded 432/288 grids) ---
if [[ "$QUICK" -eq 0 ]]; then
    KEXPR="(16-1-0- or 16-1-0.3- or 16-1-1.0-) and (1-3-113-203 or 1-3-1024-1024) and (mha-dtype or gqa-dtype)"
    run_suite upstream-fwd \
        "$PY" -m pytest block_sparse_tests/fwd/test_correctness/full_test.py \
        -q -k "$KEXPR" -p no:cacheprovider
    run_suite upstream-fwdbwd \
        "$PY" -m pytest block_sparse_tests/fwd_bwd/test_correctness/full_test.py \
        -q -k "$KEXPR" -p no:cacheprovider
fi

# --- step 2: mars/tests functional suites ---
for t in test_api_surface test_numerics test_backward test_dropout; do
    run_suite "mars-$t" "$PY" -m pytest "mars/tests/$t.py" -q -p no:cacheprovider
done

# --- summary ---
echo
echo "=============================================================="
echo "SUMMARY ($STAMP)  GPU=CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES HPCC_PATH=$HPCC_PATH"
fail=0
for i in "${!SUITE_NAMES[@]}"; do
    printf "  %-28s rc=%d  %s\n" "${SUITE_NAMES[$i]}" "${SUITE_RCS[$i]}" "${SUITE_DETAILS[$i]}"
    [[ "${SUITE_RCS[$i]}" -ne 0 ]] && fail=1
done
if [[ "$fail" -eq 0 ]]; then
    echo "ALL SUITES PASSED"
else
    echo "FAILURES PRESENT — see $LOGDIR"
fi
exit "$fail"
