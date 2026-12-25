# Shared environment for the block-sparse-attn-mars functional tests.
# Source this before running pytest manually (run_all.sh does it for you):
#   source mars/tests/env.sh
#
# HPCC_PATH must be set *before* torch is imported. LD_LIBRARY_PATH must
# include the SDK runtime dirs (libhtomp.so lives under htgpu_llvm/lib).
# GPU selection: export CUDA_VISIBLE_DEVICES=<id> before sourcing, or edit
# the default below. On the shared test machine, take the GPU lock first:
#   flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_all.sh

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LD_LIBRARY_PATH="$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# htcc toolchain per-program timeout (build-time knob, harmless at run time)
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-3}"

echo "[env.sh] HPCC_PATH=$HPCC_PATH CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
