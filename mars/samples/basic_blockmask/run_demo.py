"""Minimal block-sparse attention forward demo (Mars GPU).

Runs block_sparse_attn_func with an explicit blockmask (only selected
128x128 blocks attended) and cross-checks against a naive fp32 reference
with the same token-level mask. Self-contained (no flash_attn needed).

Run:
    CUDA_VISIBLE_DEVICES=1 python mars/samples/basic_blockmask/run_demo.py
"""

import math
import os

import torch

# HPCC_PATH must precede torch import (run under mars/tests/env.sh or export first)
if not os.environ.get("HPCC_PATH"):
    os.environ["HPCC_PATH"] = "/opt/hpcc"

from block_sparse_attn import block_sparse_attn_func  # noqa: E402


def main():
    device = "cuda"
    dtype = torch.float16
    B, S, H, D = 1, 512, 4, 64
    torch.manual_seed(0)

    q = torch.randn(B, S, H, D, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    cu = torch.tensor([0, S], dtype=torch.int32, device=device)

    # blockmask: 4x4 blocks of 128 tokens; attend diagonal + first column
    n = S // 128
    ii = torch.arange(n, device=device)[:, None]
    jj = torch.arange(n, device=device)[None, :]
    pattern = (ii == jj) | (jj == 0)  # (n, n)
    blockmask = pattern.unsqueeze(0).unsqueeze(0).expand(B, H, n, n).contiguous()

    head_mask_type = torch.ones(H, dtype=torch.int32, device=device)  # all block-sparse heads
    streaming_info = torch.zeros(2 * H, dtype=torch.int32, device=device)

    out = block_sparse_attn_func(
        q.reshape(B * S, H, D), k.reshape(B * S, H, D), v.reshape(B * S, H, D),
        cu, cu, head_mask_type, streaming_info, blockmask, S, S, 0.0,
    )
    out = out.reshape(B, S, H, D)

    # naive fp32 reference with the same token-level mask
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.einsum("bqhd,bkhd->bhqk", qf, kf) / math.sqrt(D)
    tok_mask = blockmask[0, 0].repeat_interleave(128, 0).repeat_interleave(128, 1)  # (S,S)
    scores = scores.masked_fill(~tok_mask[None, None], float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    ref = torch.einsum("bhqk,bkhd->bqhd", attn, vf)

    diff = (out.float() - ref).abs().max().item()
    print(f"output shape: {tuple(out.shape)}  finite: {torch.isfinite(out).all().item()}")
    print(f"max|kernel - fp32_ref| = {diff:.6f}  (gate: <= 2x pytorch-fp16 deviation)")
    # fp16 pytorch reference deviation for the gate
    ref16 = torch.einsum("bhqk,bkhd->bqhd", attn.to(dtype), v).float()
    pdiff = (ref16.float() - ref).abs().max().item()
    print(f"pytorch-fp16 deviation = {pdiff:.6f}  -> gate {'PASS' if diff <= 2 * pdiff else 'FAIL'}")
    assert diff <= 2 * pdiff, "block-sparse forward deviates beyond gate"
    print("DEMO OK")


if __name__ == "__main__":
    main()
