"""Backward (gradient) tests (category: 算子 — fwd+bwd kernels).

Gate (upstream): maxdiff(d{q,k,v}, fp32-ref) <= 3 * maxdiff(pytorch-ref, fp32-ref).

Focus areas mapped to the htcore execution-model adaptations:
- dQ accumulation through TiledMmadQ::partition_C (adaptation item 6)
- hdim32 backward must keep kBlockM=128 (item 9 — kBlockM=64 degenerates the
  gmem-copy atom and produces wrong gradients; this suite regresses that trap)
- gmem copy thread layouts parameterized by kNThreads (item 2)
- dropout backward reproduces the forward pattern (item 5): the reference is
  fed the keep-mask decoded from the kernel's S_dmask buffer.
"""

import math

import pytest
import torch

from block_sparse_attn import block_sparse_attn_func

from bsa_test_utils import (
    BLOCK,
    expand_blockmask,
    gate_maxdiff,
    make_blockmask,
    make_varlen_qkv,
    per_seq_reference,
    random_blockmask,
)

DTYPES = [torch.float16, torch.bfloat16]


def _ref_grads(data, hmt, bm, causal, dtype, dropout_keep=None, p_dropout=0.0):
    """Autograd reference for dq/dk/dv over varlen sequences, in `dtype`.

    dropout_keep: optional (B, H, Sq, Sk) bool keep-mask (True = keep). When
    given, the reference applies the same dropout (zero dropped positions,
    scale by 1/(1-p)) so gradients are compared under the identical pattern.
    Call with dtype=torch.float32 for the fp32 reference and with the kernel
    dtype for the pytorch reference (upstream gate needs both).
    """
    from block_sparse_attn.block_sparse_attn_interface import replace_ones_with_count

    # interface variant returns (tensor, ones_num)
    hmt_c, _n = replace_ones_with_count(hmt.clone())
    grads = []
    B = len(data["cu_q"]) - 1
    for b in range(B):
        sq = int(data["cu_q"][b + 1] - data["cu_q"][b])
        sk = int(data["cu_k"][b + 1] - data["cu_k"][b])
        q = data["q"][data["cu_q"][b]:data["cu_q"][b + 1]].transpose(0, 1).to(dtype).requires_grad_(True)
        k = data["k"][data["cu_k"][b]:data["cu_k"][b + 1]].transpose(0, 1).to(dtype).requires_grad_(True)
        v = data["v"][data["cu_k"][b]:data["cu_k"][b + 1]].transpose(0, 1).to(dtype).requires_grad_(True)
        if k.shape[0] != q.shape[0]:
            g = q.shape[0] // k.shape[0]
            k = k.repeat_interleave(g, dim=0)
            v = v.repeat_interleave(g, dim=0)
        H = q.shape[0]
        nrow, ncol = (sq + BLOCK - 1) // BLOCK, (sk + BLOCK - 1) // BLOCK
        idx_q = torch.arange(sq, device=q.device)[:, None]
        idx_k = torch.arange(sk, device=q.device)[None, :]
        causal_tok = idx_k <= idx_q + (sk - sq)
        token_mask = torch.zeros(H, sq, sk, dtype=torch.bool, device=q.device)
        for h in range(H):
            t = int(hmt_c[h])
            if t == 0:
                token_mask[h] = causal_tok if causal else True
            elif t > 0:
                token_mask[h] = expand_blockmask(bm[b, t - 1, :nrow, :ncol].unsqueeze(0).unsqueeze(0))[0, 0, :sq, :sk]
                if causal:
                    token_mask[h] &= causal_tok
        scale = 1.0 / math.sqrt(q.shape[-1])
        # NOTE: use matmul, not 3D einsum — torch.einsum with batchless 3D
        # operands is unreliable on this stack (verified wrong results for
        # (8,203,203)@(8,203,64) fp32; 4D/matmul/bmm are correct).
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        scores = scores.masked_fill(~token_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        empty_rows = ~token_mask.any(dim=-1)
        attn = attn.masked_fill(empty_rows.unsqueeze(-1).expand_as(attn), 0.0)
        if dropout_keep is not None:
            keep = dropout_keep[b, :, :sq, :sk]
            attn = attn.masked_fill(~keep, 0.0) * (1.0 / (1.0 - p_dropout))
        out = torch.matmul(attn, v)
        grads.append((q, k, v, out))
    return grads


class TestBackward:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("head_dim", [32, 64, 128])
    def test_blockmask_gradients(self, dtype, head_dim):
        """dq/dk/dv vs fp32 reference, block-sparse + dense heads, no dropout."""
        H, n_bs = 8, 4
        # batch-uniform (ragged blockmask boundary = KI-BSA-01, tracked in
        # test_numerics.TestKnownBoundary)
        seqlens = [203, 203]
        data = make_varlen_qkv(seqlens, seqlens, H, H, head_dim, dtype)
        for t in (data["q"], data["k"], data["v"]):
            t.requires_grad_(True)
        hmt = torch.tensor([0] * (H - n_bs) + [1] * n_bs, dtype=torch.int32, device="cuda")
        nrow = ncol = (max(seqlens) + BLOCK - 1) // BLOCK
        bm = torch.cat([
            make_blockmask(1, 1, nrow, ncol, lambda i, j: i == j, "cuda"),
            random_blockmask(1, 1, nrow, ncol, 0.3, "cuda", seed=21),
            random_blockmask(1, 1, nrow, ncol, 0.7, "cuda", seed=22),
            make_blockmask(1, 1, nrow, ncol, lambda i, j: j <= i + 1, "cuda"),
        ], dim=1).expand(len(seqlens), n_bs, nrow, ncol)
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        out = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, bm,
            data["max_q"], data["max_k"], 0.0,
        )
        torch.random.manual_seed(99)
        dout = torch.randn_like(out)
        out.backward(dout)
        refs32 = _ref_grads(data, hmt, bm, False, torch.float32)
        refs_pt = _ref_grads(data, hmt, bm, False, dtype)
        for b in range(len(seqlens)):
            dout_b = dout[data["cu_q"][b]:data["cu_q"][b + 1]].transpose(0, 1).float()
            gq32, gk32, gv32 = torch.autograd.grad(refs32[b][3], refs32[b][:3], grad_outputs=dout_b)
            gqpt, gkpt, gvpt = torch.autograd.grad(refs_pt[b][3], refs_pt[b][:3], grad_outputs=dout_b.to(dtype))
            lo_q, hi_q = int(data["cu_q"][b]), int(data["cu_q"][b + 1])
            lo_k, hi_k = int(data["cu_k"][b]), int(data["cu_k"][b + 1])
            for name, kg, rg32, rgpt in (
                ("dq", data["q"].grad[lo_q:hi_q].transpose(0, 1), gq32, gqpt),
                ("dk", data["k"].grad[lo_k:hi_k].transpose(0, 1), gk32, gkpt),
                ("dv", data["v"].grad[lo_k:hi_k].transpose(0, 1), gv32, gvpt),
            ):
                kd = (kg.float() - rg32.float()).abs().max().item()
                pd = (rgpt.float() - rg32.float()).abs().max().item()
                if pd == 0.0:
                    scale = max(rg32.abs().max().item(), 1e-6)
                    assert kd <= 0.02 * scale + 1e-4, \
                        f"hdim{head_dim} {dtype} b{b} {name}: diff {kd} (pytorch ref exact)"
                else:
                    assert kd <= 3.0 * pd, \
                        f"hdim{head_dim} {dtype} b{b} {name}: kernel diff {kd} > 3x pytorch diff {pd}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dropout_pattern_reproduced(self, dtype):
        """fwd+bwd with dropout: gradients match reference using the kernel's
        own keep-mask (decoded from S_dmask) — fwd/bwd dropout patterns agree."""
        H, n_bs = 8, 4
        seqlens = [256]
        p = 0.17
        data = make_varlen_qkv(seqlens, seqlens, H, H, 64, dtype, seed=23)
        for t in (data["q"], data["k"], data["v"]):
            t.requires_grad_(True)
        hmt = torch.tensor([0] * (H - n_bs) + [1] * n_bs, dtype=torch.int32, device="cuda")
        nrow = ncol = 2
        bm = random_blockmask(1, n_bs, nrow, ncol, 0.5, "cuda", seed=24)
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        torch.random.manual_seed(1234)
        out, lse, s_dmask = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, bm,
            data["max_q"], data["max_k"], p,
            deterministic=True, return_attn_probs=True,
        )
        sq, sk = seqlens[0], seqlens[0]
        # decode keep-mask: S_dmask >= 0 on attended positions (sign-bit encoding)
        keep = (s_dmask[0, :, :sq, :sk] >= 0)  # (H, sq, sk)
        attended = torch.zeros_like(keep)
        for h in range(H):
            t = 0 if h < H - n_bs else 1
            if t == 1:
                bm_h = bm[0, h - (H - n_bs)]
                attended[h] = expand_blockmask(bm_h.unsqueeze(0).unsqueeze(0))[0, 0, :sq, :sk]
            else:
                attended[h] = True
        keep = keep & attended
        dout = torch.randn_like(out)
        out.backward(dout)
        refs32 = _ref_grads(data, hmt, bm, False, torch.float32,
                            dropout_keep=keep.unsqueeze(0), p_dropout=p)
        refs_pt = _ref_grads(data, hmt, bm, False, dtype,
                             dropout_keep=keep.unsqueeze(0), p_dropout=p)
        dout_b = dout[:sq].transpose(0, 1).float()
        gq32, gk32, gv32 = torch.autograd.grad(refs32[0][3], refs32[0][:3], grad_outputs=dout_b)
        gqpt, gkpt, gvpt = torch.autograd.grad(refs_pt[0][3], refs_pt[0][:3], grad_outputs=dout_b.to(dtype))
        for name, kg, rg32, rgpt in (
            ("dq", data["q"].grad[:sq].transpose(0, 1), gq32, gqpt),
            ("dk", data["k"].grad[:sk].transpose(0, 1), gk32, gkpt),
            ("dv", data["v"].grad[:sk].transpose(0, 1), gv32, gvpt),
        ):
            kd = (kg.float() - rg32.float()).abs().max().item()
            pd = (rgpt.float() - rg32.float()).abs().max().item()
            if pd == 0.0:
                scale = max(rg32.abs().max().item(), 1e-6)
                assert kd <= 0.02 * scale + 1e-4, \
                    f"dropout {dtype} {name}: diff {kd} (pytorch ref exact)"
            else:
                assert kd <= 3.0 * pd, \
                    f"dropout {dtype} {name}: kernel diff {kd} > 3x pytorch diff {pd}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_backward_determinism(self, dtype):
        """Same seed + deterministic=True -> bit-identical gradients."""
        H = 8
        data = make_varlen_qkv([256], [256], H, H, 64, dtype, seed=29)
        hmt = torch.tensor([1] * H, dtype=torch.int32, device="cuda")
        bm = random_blockmask(1, H, 2, 2, 0.5, "cuda", seed=30)
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        grads = []
        for _ in range(2):
            for t in (data["q"], data["k"], data["v"]):
                t.requires_grad_(True)
                t.grad = None
            torch.random.manual_seed(777)
            out = block_sparse_attn_func(
                data["q"], data["k"], data["v"],
                data["cu_q"], data["cu_k"], hmt, si, bm,
                256, 256, 0.17, deterministic=True,
            )
            out.sum().backward()
            grads.append((data["q"].grad.clone(), data["k"].grad.clone(), data["v"].grad.clone()))
        for i in range(3):
            assert torch.equal(grads[0][i], grads[1][i]), f"non-deterministic grad #{i}"

    def test_streaming_backward_finite(self):
        """Streaming-head backward produces finite gradients (block streaming)."""
        from block_sparse_attn import block_streaming_attn_func

        H = 8
        data = make_varlen_qkv([256], [256], H, H, 64, torch.float16, seed=31)
        for t in (data["q"], data["k"], data["v"]):
            t.requires_grad_(True)
        hmt = torch.tensor([-1] * 4 + [0] * 4, dtype=torch.int32, device="cuda")
        si = torch.tensor([1, 2] * H, dtype=torch.int32, device="cuda")
        out = block_streaming_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, 256, 256, 0.17,
            True, None, True,
        )
        out.sum().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all()
                   for t in (data["q"], data["k"], data["v"]))
