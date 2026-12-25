"""Operator numerical-contract tests (category: 算子).

Verifies the block-sparse attention kernels (forward) against an fp32 naive
reference with the upstream correctness gate:

    maxdiff(kernel, fp32-ref) <= 2 * maxdiff(pytorch-ref-in-kernel-dtype, fp32-ref)

Coverage dimensions: dtype (fp16/bf16) x mha/gqa x head dim (32/64/128) x
seqlen (ragged + aligned) x causal x blockmask pattern (dense-equiv /
diagonal / random density) x varlen batching.

These tests also exercise the htcore execution-model adaptations end-to-end:
any lane-index, row-reduction, MMA-atom or smem-tiling error shows up as a
gate failure (see mars/docs/PORT-DIFF.md for the 13-item adaptation list).
"""

import pytest
import torch

from block_sparse_attn import block_sparse_attn_func

from bsa_test_utils import (
    BLOCK,
    gate_maxdiff,
    make_blockmask,
    make_varlen_qkv,
    per_seq_reference,
    random_blockmask,
)

DTYPES = [torch.float16, torch.bfloat16]


def _run_and_gate(data, hmt, bm, causal, dtype, mult=2.0, tag=""):
    out = block_sparse_attn_func(
        data["q"], data["k"], data["v"],
        data["cu_q"], data["cu_k"], hmt,
        torch.zeros(2 * hmt.shape[0], dtype=torch.int32, device="cuda"),
        bm, data["max_q"], data["max_k"], 0.0,
        is_causal=causal,
    )
    assert out.shape == data["q"].shape, f"{tag}: shape {out.shape}"
    assert out.dtype == dtype and torch.isfinite(out).all(), f"{tag}: dtype/finiteness"
    refs = per_seq_reference(data, hmt, bm, None, causal, dtype)
    worst = None
    for b, (ref32, refd, _) in enumerate(refs):
        got = out[data["cu_q"][b]:data["cu_q"][b + 1]]  # (S, H, D)
        kd, pd, ok = gate_maxdiff(got, ref32, refd, mult)
        assert ok, f"{tag} batch{b}: kernel diff {kd:.5f} > {mult}x pytorch diff {pd:.5f}"
        worst = (kd, pd) if worst is None else worst
    return worst


class TestForwardNumerics:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("mha", ["mha", "gqa"])
    @pytest.mark.parametrize("head_dim", [32, 64, 128])
    @pytest.mark.parametrize("seqlens_q,seqlens_k", [([113, 113], [203, 203]), ([256, 256], [256, 256])])
    def test_blockmask_patterns(self, dtype, mha, head_dim, seqlens_q, seqlens_k):
        """Blockmask diagonal / random-0.3 / all-skip patterns vs fp32 ref.

        Batch-uniform lengths (the blockmask is sized by max_seqlen; ragged
        batches with large length variance hit the documented KI-BSA-01
        boundary — see test_known_boundary_ragged_blockmask below).
        """
        H = 8 if mha == "mha" else 16
        HK = H if mha == "mha" else 4
        n_bs = 4
        data = make_varlen_qkv(seqlens_q, seqlens_k, H, HK, head_dim, dtype)
        hmt = torch.tensor([0] * (H - n_bs) + [1] * n_bs, dtype=torch.int32, device="cuda")
        nrow = (max(seqlens_q) + BLOCK - 1) // BLOCK
        ncol = (max(seqlens_k) + BLOCK - 1) // BLOCK
        # head 0: diagonal-only mask; head 1: random 0.3; head 2: random 0.7;
        # head 3: all-skip (output must be zero for those rows)
        bms = []
        bms.append(make_blockmask(1, 1, nrow, ncol, lambda i, j: i == j, "cuda"))
        bms.append(random_blockmask(1, 1, nrow, ncol, 0.3, "cuda", seed=11))
        bms.append(random_blockmask(1, 1, nrow, ncol, 0.7, "cuda", seed=12))
        bms.append(make_blockmask(1, 1, nrow, ncol, lambda i, j: torch.zeros_like(i + j, dtype=torch.bool), "cuda"))
        bm = torch.cat([b.expand(len(seqlens_q), 1, nrow, ncol) for b in bms], dim=1)
        _run_and_gate(data, hmt, bm, False, dtype, tag=f"pat d{head_dim} {mha} {dtype}")
        # all-skip heads must produce zeros
        out = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt,
            torch.zeros(2 * H, dtype=torch.int32, device="cuda"),
            bm, data["max_q"], data["max_k"], 0.0,
        )
        skip_head = H - 1
        assert out[:, skip_head, :].abs().max().item() == 0.0, "all-skip head must be zero"

    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("head_dim", [32, 64, 128])
    def test_causal(self, dtype, head_dim):
        """Causal masking on dense + block-sparse heads."""
        H = 8
        n_bs = 4
        seqlens_q, seqlens_k = [203, 203], [203, 203]
        data = make_varlen_qkv(seqlens_q, seqlens_k, H, H, head_dim, dtype)
        hmt = torch.tensor([0] * (H - n_bs) + [1] * n_bs, dtype=torch.int32, device="cuda")
        nrow = ncol = (max(seqlens_q) + BLOCK - 1) // BLOCK
        # causal-aware blockmask: row block i may only use col blocks <= i (+1)
        bm = make_blockmask(len(seqlens_q), n_bs, nrow, ncol,
                            lambda i, j: j <= i + 1, "cuda")
        _run_and_gate(data, hmt, bm, True, dtype, tag=f"causal d{head_dim} {dtype}")

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dense_equivalence_sdpa(self, dtype):
        """All-dense call must match torch SDPA (math backend) closely."""
        B, S, H, D = 2, 256, 4, 64
        g = torch.Generator(device="cpu").manual_seed(5)
        q = torch.randn(B, S, H, D, generator=g, dtype=torch.float32).to("cuda", dtype)
        k = torch.randn(B, S, H, D, generator=g, dtype=torch.float32).to("cuda", dtype)
        v = torch.randn(B, S, H, D, generator=g, dtype=torch.float32).to("cuda", dtype)
        cu = torch.tensor([0, S, 2 * S], dtype=torch.int32, device="cuda")
        hmt = torch.zeros(H, dtype=torch.int32, device="cuda")
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        out = block_sparse_attn_func(q.reshape(B * S, H, D), k.reshape(B * S, H, D),
                                     v.reshape(B * S, H, D), cu, cu, hmt, si, None,
                                     S, S, 0.0)
        out_bshd = out.reshape(B, S, H, D).transpose(1, 2)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2).float(), k.transpose(1, 2).float(), v.transpose(1, 2).float(),
        ) if hasattr(torch.nn.functional, "scaled_dot_product_attention") else None
        if ref is None:
            pytest.skip("SDPA API not available in this torch build")
        d = (out_bshd.float() - ref).abs().max().item()
        # fp16/bf16 kernel vs fp32 SDPA: loose but meaningful bound
        assert d < 0.05, f"SDPA cross-check diff {d}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_ragged_batch_independence(self, dtype):
        """Two ragged sequences in one varlen call == separate single calls.

        Dense heads only: the ragged blockmask boundary (KI-BSA-01) is
        covered separately by test_known_boundary_ragged_blockmask.
        """
        H, D = 4, 64
        s1, s2 = 137, 291
        # joint call
        data = make_varlen_qkv([s1, s2], [s1, s2], H, H, D, dtype, seed=13)
        hmt = torch.zeros(H, dtype=torch.int32, device="cuda")
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        out_j = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, None,
            data["max_q"], data["max_k"], 0.0,
        )
        # separate calls with the same tensors (slices share storage)
        out_s = []
        for b, sl in enumerate([s1, s2]):
            cu1 = torch.tensor([0, sl], dtype=torch.int32, device="cuda")
            o = block_sparse_attn_func(
                data["q"][data["cu_q"][b]:data["cu_q"][b + 1]],
                data["k"][data["cu_k"][b]:data["cu_k"][b + 1]],
                data["v"][data["cu_k"][b]:data["cu_k"][b + 1]],
                cu1, cu1, hmt, si, None, sl, sl, 0.0,
            )
            out_s.append(o)
        d0 = (out_j[:s1] - out_s[0]).abs().max().item()
        d1 = (out_j[s1:] - out_s[1]).abs().max().item()
        assert d0 == 0.0 and d1 == 0.0, f"varlen batching changed results: {d0}, {d1}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_sparse_mask_takes_effect(self, dtype):
        """Sparser blockmask must change the output (mask is honored)."""
        H, D = 4, 64
        seqlens = [256]
        data = make_varlen_qkv(seqlens, seqlens, H, H, D, dtype, seed=17)
        nrow = ncol = 2
        hmt_dense = torch.zeros(H, dtype=torch.int32, device="cuda")
        hmt_sparse = torch.tensor([1] * H, dtype=torch.int32, device="cuda")
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        sparse_bm = make_blockmask(1, H, nrow, ncol, lambda i, j: (j == 0), "cuda")
        # dense-only call: base_blockmask must be None (0 block-sparse heads)
        out_dense = block_sparse_attn_func(
            data["q"], data["k"], data["v"], data["cu_q"], data["cu_k"],
            hmt_dense, si, None, 256, 256, 0.0)
        out_sparse = block_sparse_attn_func(
            data["q"], data["k"], data["v"], data["cu_q"], data["cu_k"],
            hmt_sparse, si, sparse_bm, 256, 256, 0.0)
        d = (out_dense - out_sparse).abs().max().item()
        assert d > 1e-3, "blockmask sparsity had no effect on the output"


class TestKnownBoundary:
    @pytest.mark.xfail(
        reason="KI-BSA-01: ragged batch where a batch's actual_seqlen_k is "
               "shorter than the blockmask column dimension (rounded max "
               "seqlen) drops the lowest attended column block for affected "
               "q rows (fwdBlockmask max_block_idx caps the CSR position "
               "scan). Upstream suites vary lengths only within 20 tokens "
               "of max, so this boundary is outside the recorded grids.",
        strict=False,
    )
    @pytest.mark.parametrize("dtype", [torch.float16])
    def test_known_boundary_ragged_blockmask(self, dtype):
        """Executable repro of KI-BSA-01 (expected to FAIL until fixed)."""
        data = make_varlen_qkv([256, 512], [256, 512], 4, 4, 64, dtype, seed=61)
        # row block 1 of the mask attends col blocks {0,1,2}; col block 2
        # (tokens 256-383) is entirely out of range for the 256-token batch.
        bm = torch.zeros(2, 4, 4, 4, dtype=torch.bool, device="cuda")
        bm[:, :, 0, :] = True
        bm[:, :, 1, 0] = True
        bm[:, :, 1, 1] = True
        bm[:, :, 1, 2] = True
        bm[:, :, 2, 0] = True
        bm[:, :, 3, 0] = True
        hmt = torch.tensor([1] * 4, dtype=torch.int32, device="cuda")
        si = torch.zeros(8, dtype=torch.int32, device="cuda")
        out = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, bm, 512, 512, 0.0,
        )
        refs = per_seq_reference(data, hmt, bm, None, False, dtype)
        lo, hi = 0, int(data["cu_q"][1])  # batch0 (256 tokens)
        d = (out[lo:hi].float() - refs[0][0].float()).abs().max().item()
        # trimmed-reference contract: batch0 row block 1 attends {0,1}
        assert d < 0.01, f"KI-BSA-01 boundary: batch0 maxdiff {d}"
