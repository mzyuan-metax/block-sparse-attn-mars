"""Block-sparse attention performance benchmark (Mars GPU real card).

Same-stack comparison at matched shapes/dtype:
- BSA fwd at blockmask densities 1.0 / 0.3 / 0.1 (block-sparse gain)
- flash_attn_varlen_func (FlashAttention-2 Mars port) — same-stack dense ref
- torch SDPA (fp16; math backend on this stack) — framework-native ref

Timing: CUDA events, warmup + repeats, median. Run under the GPU lock:
    CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_bsa.py
Output: human-readable table + machine-readable CSV path (printed).
"""

import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tests"))

from block_sparse_attn import block_sparse_attn_func  # noqa: E402

try:
    from flash_attn import flash_attn_varlen_func  # noqa: E402
    HAS_FA = True
except Exception:
    HAS_FA = False


def make_inputs(B, S, H, HK, D, dtype, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(B * S, H, D, generator=g, dtype=torch.float32).to("cuda", dtype)
    k = torch.randn(B * S, HK, D, generator=g, dtype=torch.float32).to("cuda", dtype)
    v = torch.randn(B * S, HK, D, generator=g, dtype=torch.float32).to("cuda", dtype)
    cu = torch.arange(0, (B + 1) * S, S, dtype=torch.int32, device="cuda")
    return q, k, v, cu


def make_blockmask(B, H, S, density, seed=1):
    """(B, H, nrow, ncol) bool blockmask at 128x128 granularity."""
    n = (S + 127) // 128
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = torch.rand(B, H, n, n, generator=g) < density
    m[..., 0] = True  # at least one block per row
    return m.to("cuda")


def time_fn(fn, warmup=3, repeats=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]  # median ms


def main():
    dtype = torch.float16
    configs = [
        # (B, S, H, HK, D)
        (1, 1024, 8, 8, 64),
        (1, 2048, 8, 8, 64),
        (2, 1024, 16, 16, 128),
        (1, 4096, 8, 8, 64),
    ]
    densities = [1.0, 0.3, 0.1]
    rows = []
    print(f"{'B':>2} {'S':>5} {'H':>3} {'D':>4} | {'BSA-1.0':>9} {'BSA-0.3':>9} {'BSA-0.1':>9} "
          f"{'FA2':>9} {'SDPA':>9} | {'gain0.3':>8} {'gain0.1':>8}")
    print("-" * 100)
    for (B, S, H, HK, D) in configs:
        q, k, v, cu = make_inputs(B, S, H, HK, D, dtype)
        hmt = torch.ones(H, dtype=torch.int32, device="cuda")  # all block-sparse heads
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        bsa_ms = {}
        for dens in densities:
            bm = make_blockmask(B, H, S, dens)
            ms = time_fn(lambda: block_sparse_attn_func(
                q, k, v, cu, cu, hmt, si, bm, S, S, 0.0))
            bsa_ms[dens] = ms
        # FA2 (same-stack dense reference)
        fa_ms = float("nan")
        if HAS_FA:
            q_fa = q.detach().clone().requires_grad_(False)
            fa_ms = time_fn(lambda: flash_attn_varlen_func(
                q_fa, k.detach().clone(), v.detach().clone(),
                cu, cu, S, S, 0.0, False, None))
        # SDPA (framework-native; math backend on this stack)
        q4 = q.view(B, S, H, D).transpose(1, 2)
        k4 = k.view(B, S, HK, D).transpose(1, 2)
        v4 = v.view(B, S, HK, D).transpose(1, 2)
        if HK != H:
            rep = H // HK
            k4 = k4.repeat_interleave(rep, dim=1)
            v4 = v4.repeat_interleave(rep, dim=1)
        sdpa_ms = time_fn(lambda: torch.nn.functional.scaled_dot_product_attention(
            q4, k4, v4))
        gain03 = bsa_ms[1.0] / bsa_ms[0.3] if bsa_ms[0.3] > 0 else float("nan")
        gain01 = bsa_ms[1.0] / bsa_ms[0.1] if bsa_ms[0.1] > 0 else float("nan")
        rows.append([B, S, H, HK, D, bsa_ms[1.0], bsa_ms[0.3], bsa_ms[0.1],
                     fa_ms, sdpa_ms, gain03, gain01])
        print(f"{B:>2} {S:>5} {H:>3} {D:>4} | {bsa_ms[1.0]:>9.3f} {bsa_ms[0.3]:>9.3f} "
              f"{bsa_ms[0.1]:>9.3f} {fa_ms:>9.3f} {sdpa_ms:>9.3f} | {gain03:>8.2f} {gain01:>8.2f}")
    out = os.path.join(os.path.dirname(__file__), "bench_bsa_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["B", "S", "H", "HK", "D", "bsa_d1.0_ms", "bsa_d0.3_ms", "bsa_d0.1_ms",
                    "fa2_ms", "sdpa_ms", "gain_vs_d1.0_at_0.3", "gain_vs_d1.0_at_0.1"])
        w.writerows(rows)
    print(f"\nCSV: {out}")
    print(f"device: {torch.cuda.get_device_name(0)}  dtype: {dtype}  "
          f"torch: {torch.__version__}")


if __name__ == "__main__":
    main()
