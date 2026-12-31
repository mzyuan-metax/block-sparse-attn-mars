# block-sparse-attn-mars 构建与验证（HPCC 栈）

Upstream [mit-han-lab/Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)
**0.0.2** source (block sparse attention kernels, FlashAttention-2.4.2-derived),
ported to run natively on **Mars HTHPCC (hpcc)** GPUs.
Built against HPCC SDK 3.10.2.6 + torch 2.13 + Python 3.12.



> **Mars 版本**：`block-sparse-attn0.0.2-hpcc3.10.2.6`。

## Why this is more than a rename

Mars htcore GPUs execute warps of **64 lanes** with a native **16x16x16** MMA unit,
while the upstream kernels are written for NVIDIA SM80 (32-lane warps, 16x8x16 MMA).
The port therefore adapts the execution model, not just identifiers:

- **MMA atoms**: `SM80_16x8x16_F32F16F16F32_TN` / `..._BF16...` →
  `HPCC_16x16x16_F32F16F16F32` / `HPCC_16x16x16_F32BF16BF16F32`
  (SDK cute atoms, `ThrID = 64`). These atoms have `ALayout == BLayout == CLayout`,
  so the QK^T accumulator fragment is directly usable as the P@V A-operand —
  the m16n8 register reshapes (`convert_layout_rowcol_Aregs`) are gone.
- **Thread model**: `kNThreads = kNWarps * 64`; all warp-relative indexing
  (`tidx / 32` → `tidx / 64`, mask row `lane % 16`, column segment `lane / 16`,
  dropout blocks 16x32 → 16x64/16x16-tile granularity) updated in fwd/bwd kernels,
  masks (causal/local/streaming/alibi) and epilogues.
- **Row reductions**: softmax max/sum reduce across the lanes sharing a row
  (`{r, r+16, r+32, r+48}`, `Partialreduce64`) instead of the NVIDIA quad pattern;
  all shuffle masks widened to 64-bit.
- **S_dmask output**: written through the MMA's own `partition_C` mapping
  (layout-exact) instead of the hand-matched `GmemTiledCopyP` enumeration.
- **Dropout**: element-wise philox application keyed by each element's 16x16 tile
  and column-within-tile position — layout-independent, so forward and backward
  reproduce identical patterns (the `offset` carries no per-thread term).
- **Backward dQ accumulation**: dQaccum reads/writes pair fragment values with gmem
  positions through `TiledMmadQ::partition_C` (the old enumerations were hand-matched
  to m16n8/256-thread layouts); gmem copy thread layouts parameterized by `kNThreads`.
- **Smem copies**: LDSM (`ldmatrix`) atoms replaced by `DefaultCopy` — the SDK's LDSM
  emulation only serves lanes < 32 of a 64-lane warp; `warpcontiguousN` copy helpers
  (which hardcode the m16n8 ValLayout=2 assumption) replaced by plain
  `make_tiled_copy_B/C`.
- **cp.async**: `Has_cp_async = false` (the SDK emulates cp.async synchronously);
  the `cp_async_fence/wait` calls degrade to no-ops.
- **Shared-memory re-tiling**: the target allows only 64KB smem per block (the NVIDIA
  128x128 tiles need ~128KB). Fwd/bwd tiles re-chosen per head dim:
  hdim32 fwd `(128,64)` / bwd `(128,64)`, hdim64 `(64,64)`, hdim128 `(32,64)`;
  all TiledMmaSdP/dKV/dQ atom layouts use NS=1 (every warp along M). The hdim32
  backward tile must keep `kBlockM=128`: with `kBlockM=64` the gmem-copy atom
  degenerates to a single M-pass (ATOM_M=1) and the backward gradients come out
  wrong on htcore — `kBlockM=128` restores ATOM_M=2, as on the working
  hdim64/128 configs.
- **S_dmask write path**: partitioned through the MMA's own `partition_C` (natural
  `(row, col)` gmem placement, mechanism-verified) and advanced in lockstep with
  the legacy `tPgP` pointer — including the blockmask *skip* iterations, where no
  write happens but the position must still advance or later tiles land shifted.
- **Python-side contract**: `_get_block_size()` returns the htcore tile sizes, and
  `convert_flash_attn_S_to_softmax()` skips the NVIDIA m16n8k16 fragment-scatter
  decode (the S_dmask buffer is already in natural order on this target).
- **cutlass → hctlass** (SDK CUTLASS port); bundled `csrc/cutlass` submodule unused.
- **PTX portability** (htcore-unsupported instructions → bit-exact portable C++):
  `cvt.rn.relu.f16x2.f32`, `mul.wide.u32` (philox), `set.le.u32.f16x2` (superseded by
  the element-wise dropout rewrite).
- `setup.py`: skips the CUDA >= 11.7 gate under `HPCC_PATH` (cu-bridge reports a lower
  compat version while targeting htcore).

## Build

```bash
export CUDA_HOME=$HOME/fa-cudir        # bin/nvcc,gnu wrappers -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE
export FLASH_ATTN_LOCAL_VERSION=mars3.10.2.6   # optional: +local version suffix

python setup.py bdist_wheel -d dist
# → dist/block_sparse_attn-0.0.2+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
```

## Real-card verification (Mars GPU)

Verified on 2x Mars GPU (HPCC SDK 3.10.2.6, torch 2.13, Python 3.12,
`CUDA_VISIBLE_DEVICES` pinned per run), using the trimmed upstream correctness
suites (`block_sparse_tests/{fwd,fwdbwd}`):

| suite | tests | result |
|---|---|---|
| `fwd/full_test.py` (2 dtype x 2 mha/gqa x 3 head dims x 2 seqlen configs x 3 causal combos x 2 dropout x 3 sparsity) | 432 | **432 passed** |
| `fwdbwd/full_test.py` (same grid, fwd+bwd) | 288 | **288 passed** |

Assertion gates (upstream): `maxdiff(kernel, fp32-ref) <= 2x maxdiff(fp16-pytorch-ref,
fp32-ref)` for fwd (3x for dq/dk/dv). Measured margins are comfortable — e.g.
1024x1024 D=128 causal+dropout: fwd 0.00098 vs pytorch-ref 0.00195;
dq/dk/dv 0.00195 vs 0.00195. Kernel dropout fraction matches the requested rate
(0.172 for p=0.17) and fwd/bwd reproduce identical patterns. Varlen padding,
blockmask sparsity (0/0.3/1.0), streaming + exact-streaming masks, sink/local
window heads, alibi-free paths, mha and gqa, fp16 and bf16 all covered.

### Re-verification and extension (2026-12-25)

- **Repro of the recorded conclusions**: fwd 432 passed (14.99s), fwdbwd 288 passed
  (13.69s) — same `-k` subset grid as the original run (nheads=16 / batch=1 /
  sparsity{0,0.3,1.0} / sink1-local3 / seqlen{113x203, 1024x1024} / mha+gqa).
- **Extended sampling beyond the original grid** (all passed, 0 failures):
  fwd 2904 cases (mqa 216; nheads32/batch2 432; sparsity{0.1,0.7} x 8 seqlens
  1536; exact-streaming sink64/local256 720) + fwdbwd 1200 cases (mqa 144;
  nheads32/batch2 288; sparsity{0.1,0.7} x 8 seqlens 768).
- **Environment equivalence**: installed wheel `.so` md5 identical to the archived
  wheel (`7baae1bc...`); source diff vs HEAD is comment-level only.

### Test coverage details (§6A)

Reproducible entry: `bash mars/tests/run_all.sh` (auto-exports HPCC_PATH; takes the
GPU lock when present; `--quick` skips the upstream grids). Full run 2026-12-25:
**ALL SUITES PASSED** — upstream-fwd 432, upstream-fwdbwd 288, mars-test_api_surface
24, mars-test_numerics 36 + 1 xfail, mars-test_backward 11, mars-test_dropout 12.

| category | list | coverage |
|---|---|---|
| Operators | `mars/reports/ops-coverage.md` | 12/16 supported (75.0%); 4 unsupported with concrete reasons |
| Function API | `mars/reports/api-coverage.md` | 9/10 supported (90.0%); 1 unsupported (upstream defect) |

The 1 xfail is the executable repro of KI-BSA-01 (ragged-batch blockmask boundary,
`mars/docs/KNOWN-ISSUES.md`); it flips to PASS/XPASS when fixed. Demo:
`mars/samples/basic_blockmask/` gate PASS on card. Performance baseline and
block-sparse gain ledger: `mars/PERF.md` + `mars/benchmarks/`.

### Known limits

- KI-BSA-01: ragged batches with large length variance + blockmasks whose column
  entries exceed a batch's actual_seqlen → affected q rows lose the lowest attended
  column block (fwd and bwd). Workaround: keep per-batch lengths within block
  granularity. Status: pending deep-dive (upstream-inherited iterator cap).
- KI-BSA-02: `torch.einsum` with batchless 3D operands is unreliable on this
  stack (matmul/bmm/4D correct). Test references use matmul; kernels unaffected.
- KI-BSA-03: `bert_padding.unpad_input_for_concatenated_sequences` unusable
  (upstream defect, not fixed — port fidelity).
- KI-BSA-04: exact_streaming is forward-only (upstream limitation).

### Audit record

| date | scenario | object | conclusion | false-positive handling | action |
|---|---|---|---|---|---|
| 2026-12-25 | full-tree red-line audit | repo (main, pre-push) | **AUDIT PASS** — all 6 checks zero hits (forbidden strings / CI files / ops info / README GPU model / tree-wide X-series model / README SDK version) | no false positives | cleared to push |
| 2026-12-25 | red-line fix (pre-audit) | `block_sparse_attn_interface.py` comment + this file | 4x GPU model identifiers generalized to "Mars GPU"/"htcore target" (X-series model ban, §0.6) | — | fixed before audit |
| 2026-12-31 | full-tree red-line audit (README align batch) | repo (docs alignment branch, pre-push) | **AUDIT PASS** — all 6 checks zero hits | 1 pre-audit fix: quoted model identifier in this ledger row generalized (X-series ban, §0.6); EN/CN SDK minimum-constraint unified to the ENV.md-measured value | cleared to push |

Runtime note: torch in this stack keys its hpcc integrations off `HPCC_PATH`
(`torch._utils_internal.USE_HPCC`); run tests with `HPCC_PATH=/opt/hpcc` exported.

## License

Preserves the upstream license — see [`LICENSE`](LICENSE).
