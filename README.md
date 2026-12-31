# block-sparse-attn-mars

[中文版](README_CN.md)

## 1. Overview

Block-Sparse-Attention is a library of block sparse attention kernels derived from
FlashAttention-2.4.2. It supports various sparse attention patterns — streaming
attention with token granularity, streaming attention with block granularity, and
block-sparse attention with blockmasks, local windows and sink heads — reducing
the compute and memory-bandwidth cost of long-context attention.

This repository is its native port to **Mars HTHPCC (hpcc)** GPUs:

1. **Port depth**: deep adaptation, not a rename — the execution model is rewritten
   for Mars htcore (64-lane warps, native 16x16x16 MMA) from the upstream NVIDIA
   SM80 target (32-lane warps, 16x8x16 MMA).
2. **Adaptation scope**: 13 items covering MMA atoms, warp indexing, row reductions,
   S_dmask write path, dropout, backward dQ accumulation, shared-memory copies and
   per-head-dim smem re-tiling (see [`mars/docs/PORT-DIFF.md`](mars/docs/PORT-DIFF.md)).
3. **Upstream**: [mit-han-lab/Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention) (BSD-3-Clause).
4. **License**: preserved upstream license, see [`LICENSE`](LICENSE).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| 0.0.2 | `main` (default) + `0.0.2` | Supported | Native port with execution-model rewrite (13 items); real-card fwd/fwdbwd correctness suites fully passing; functional test suite + performance baseline in `mars/` |

## 2. Features

**Supported:**

- Block-sparse attention forward and forward+backward (fwd / fwdbwd), head dims 32/64/128
- Sparse patterns: blockmasks (densities 0 / 0.1 / 0.3 / 0.7 / 1.0), streaming masks
  (token-granularity exact-streaming and block-granularity), sink / local-window heads,
  causal and non-causal combinations, varlen batching with padding
- mha / gqa / mqa head mappings, fp16 and bf16, dropout (forward/backward reproduce
  identical patterns; rates match the requested probability)
- Correctness gates follow upstream: `maxdiff(kernel, fp32-ref) <= 2x/3x maxdiff(pytorch-ref, fp32-ref)`

**Not supported / known limits:**

- exact-streaming backward (upstream limitation; use `block_streaming_attn_func` for gradients)
- alibi bias (kernel source present, no public API entry in upstream 0.0.2)
- head dims 129–256 (kernels instantiated only for 32/64/128)
- fp8 attention (hardware-gated; not part of upstream 0.0.2)
- Ragged batches with large length variance + blockmasks hit a documented boundary
  defect (KI-BSA-01); keep per-batch lengths within block-granularity tolerance
- `bert_padding.unpad_input_for_concatenated_sequences` unusable (upstream defect, KI-BSA-03)

Details: [`mars/reports/ops-coverage.md`](mars/reports/ops-coverage.md),
[`mars/reports/api-coverage.md`](mars/reports/api-coverage.md),
[`mars/docs/KNOWN-ISSUES.md`](mars/docs/KNOWN-ISSUES.md).

## 3. Functionality

- Block-sparse / streaming / dense attention in mixed-head batches (varlen layout)
- Dropout with deterministic forward/backward pattern reproduction
- Blockmask-driven compute skipping (CSR-encoded blockmasks)
- Performance baseline and block-sparse gain ledger: [`mars/PERF.md`](mars/PERF.md)

**Test coverage** (categories involved in this project):

- Operators: 12/16 supported, coverage 75.0% — forward/backward kernels, dropout,
  streaming, causal, mha/gqa/mqa, fp16/bf16, head dims 32/64/128, varlen all verified
  on real card (upstream suites 432 fwd + 288 fwdbwd reproduced; extended sampling
  4104 cases passed; 4 unsupported items with concrete reasons)
- Function API: 9/10 supported, support rate 90.0% — three public entry points plus
  kernel-contract helpers verified (1 unsupported: upstream-defective padding helper)

Lists: [`mars/reports/`](mars/reports/). Reproducible test code: [`mars/tests/`](mars/tests/).

## 4. Prompt

```text
Port mit-han-lab/Block-Sparse-Attention to Mars HTHPCC: rewrite the execution model
for 64-lane warps and 16x16x16 MMA (see mars/docs/PORT-DIFF.md for the 13 items),
build offline on the real-card machine via cu-bridge, and verify on card with the
upstream correctness suites plus mars/tests/run_all.sh under the upstream gate
maxdiff(kernel, fp32-ref) <= 2x/3x maxdiff(pytorch-ref, fp32-ref).
```

Full version and constraints: [`mars/PROMPT.md`](mars/PROMPT.md).

## 5. Build

```bash
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE

python setup.py bdist_wheel -d dist
```

Detailed steps, environment and troubleshooting: [`mars/QUICK_START.md`](mars/QUICK_START.md).

## 6. Verify

```bash
source mars/tests/env.sh
bash mars/tests/run_all.sh
```

Upstream correctness suites (full grid; the recorded 432/288 conclusions correspond
to the `-k` subset grid inside `run_all.sh`):

```bash
python -m pytest block_sparse_tests/fwd/test_correctness/full_test.py -q
python -m pytest block_sparse_tests/fwd_bwd/test_correctness/full_test.py -q
```

Test conditions and per-item data: [`AGENTS.md`](AGENTS.md) §6.

## 7. Run (Demo)

```bash
CUDA_VISIBLE_DEVICES=1 python mars/samples/basic_blockmask/run_demo.py
```

Demo list: [`mars/samples/README.md`](mars/samples/README.md). Upstream performance
scripts (require flash_attn for baseline comparison):
`block_sparse_tests/{fwd,fwd_bwd}/test_performance/`.

## 8. Requirements

- Hardware: Mars GPU
- Software: HTHPCC SDK ≥ 3.10.2.6 (kernel driver matching the SDK)
- Key dependencies:

| Dependency | Version |
|---|---|
| torch (Mars build) | 2.13.1 (platform-provided) |
| Python | 3.12 |
| einops | ≥ 0.7.0 |

Dependency file: [`mars/requirements.txt`](mars/requirements.txt);
installer: [`mars/scripts/install_deps.sh`](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release

- Tag `v0.0.2` with prebuilt wheel attachment (local version segment carries the
  mars version identifier); see the [Releases](../../releases) page.
- License and citation: see [`LICENSE`](LICENSE) (BSD-3-Clause, upstream license and
  copyright preserved); please cite the original work if it helps your research.

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
