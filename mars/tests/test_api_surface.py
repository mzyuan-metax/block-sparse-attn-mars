"""Function API surface tests (category: 函数 API).

Covers the public entry points exported by ``block_sparse_attn``:
- ``block_sparse_attn_func`` (mixed dense / block-sparse / streaming heads)
- ``token_streaming_attn_func`` (token-granularity streaming, causal+exact)
- ``block_streaming_attn_func`` (block-granularity streaming, fwd+bwd)
plus the Python-side kernel contract helpers:
- ``_get_block_size`` (htcore tile sizes per head dim)
- ``convert_blockmask`` (blockmask → kernel CSR encoding)
- ``bert_padding`` unpad/pad round-trip

Run via ``mars/tests/run_all.sh`` or:
    source mars/tests/env.sh && pytest mars/tests/test_api_surface.py -q
"""

import math

import pytest
import torch

from block_sparse_attn import (
    block_sparse_attn_func,
    token_streaming_attn_func,
    block_streaming_attn_func,
)
from block_sparse_attn.block_sparse_attn_interface import (
    _get_block_size,
    convert_blockmask,
)
from block_sparse_attn import bert_padding

from bsa_test_utils import (
    BLOCK,
    exact_streaming_token_mask,
    gate_maxdiff,
    make_varlen_qkv,
    naive_attn,
    per_seq_reference,
    random_blockmask,
    streaming_block_mask,
)

DTYPES = [torch.float16, torch.bfloat16]


# --------------------------------------------------------------------------
# kernel-contract helpers
# --------------------------------------------------------------------------

class TestBlockSizeContract:
    """Adaptation item: _get_block_size() returns htcore tile sizes.

    The 64KB-per-block shared-memory limit forces re-tiling vs NVIDIA:
    hdim<=32 -> (128, 64), hdim<=64 -> (64, 64), hdim<=128 -> (32, 64).
    """

    @pytest.mark.parametrize("head_dim,expected", [
        (32, (128, 64)),
        (64, (64, 64)),
        (128, (32, 64)),
    ])
    def test_htcore_tiles(self, head_dim, expected):
        got = _get_block_size("cuda", head_dim, False, False)
        assert tuple(got) == expected, f"hdim{head_dim}: got {got}, want {expected}"

    @pytest.mark.parametrize("head_dim", [16, 48, 96, 128])
    def test_independent_of_dropout_causal(self, head_dim):
        # on this target the tile choice is independent of dropout/causal
        a = _get_block_size("cuda", head_dim, True, True)
        b = _get_block_size("cuda", head_dim, False, False)
        assert tuple(a) == tuple(b)

    def test_head_dim_gate(self):
        with pytest.raises(AssertionError):
            _get_block_size("cuda", 512, False, False)


class TestBlockmaskConvert:
    def test_encoding_shape_dtype(self):
        bm = torch.tensor([
            [1, 0, 1],
            [1, 1, 0],
            [0, 0, 1],
        ], dtype=torch.bool, device="cuda")
        enc = convert_blockmask(bm, False)
        assert enc.dtype == torch.int32
        # output is (ncol, nrow)
        assert enc.shape == (3, 3)
        # every column lists its nonzero row indices *4 (+ first/last bits),
        # padded with -1; count of non-(-1) entries == total nonzeros
        n_true = int(bm.sum().item())
        n_enc = int((enc != -1).sum().item())
        assert n_enc == n_true

    def test_all_zero_and_all_one(self):
        z = torch.zeros(2, 2, dtype=torch.bool, device="cuda")
        o = torch.ones(2, 2, dtype=torch.bool, device="cuda")
        assert int((convert_blockmask(z, False) != -1).sum().item()) == 0
        assert int((convert_blockmask(o, False) != -1).sum().item()) == 4


class TestBertPadding:
    def test_unpad_pad_roundtrip(self):
        x = torch.randn(2, 16, 4, 8, device="cuda")
        lengths = torch.tensor([10, 16], device="cuda")
        mx = 16
        pad_mask = torch.arange(mx, device="cuda")[None, :] < lengths[:, None]
        x_unpad, indices, cu, max_seqlen = bert_padding.unpad_input(x, pad_mask)
        assert x_unpad.shape[0] == int(lengths.sum().item())
        assert torch.equal(cu.cpu(), torch.tensor([0, 10, 26], dtype=torch.int32))
        assert max_seqlen == 16
        x_pad = bert_padding.pad_input(x_unpad, indices, 2, mx)
        assert x_pad.shape == x.shape
        assert torch.equal(x_pad[pad_mask], x[pad_mask])


# --------------------------------------------------------------------------
# public entry points
# --------------------------------------------------------------------------

class TestBlockSparseAttnFunc:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_dense_heads_all_types(self, dtype):
        """All heads dense (head_mask_type=0) — basic attention path."""
        data = make_varlen_qkv([113, 256], [113, 256], 8, 8, 64, dtype)
        hmt = torch.zeros(8, dtype=torch.int32, device="cuda")
        si = torch.zeros(16, dtype=torch.int32, device="cuda")
        out = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, None,
            data["max_q"], data["max_k"], 0.0,
        )
        assert out.shape == data["q"].shape and out.dtype == dtype
        assert torch.isfinite(out).all()
        refs = per_seq_reference(data, hmt, None, None, False, dtype)
        for b, (ref32, refd, _) in enumerate(refs):
            got = out[data["cu_q"][b]:data["cu_q"][b + 1]]  # (S, H, D)
            kd, pd, ok = gate_maxdiff(got, ref32, refd, 2.0)
            assert ok, f"dense batch{b}: kernel diff {kd} > 2x pytorch diff {pd}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_mixed_head_types(self, dtype):
        """dense + block-sparse + streaming heads in one call."""
        H = 9  # 3 dense, 3 block-sparse, 3 streaming
        n_dense, n_bs = 3, 3
        # batch-uniform lengths: blockmask/streaming references are sized by
        # max_seqlen; ragged batches with large variance hit KI-BSA-01
        # (tracked in test_numerics.TestKnownBoundary)
        seqlens = [512, 512]
        data = make_varlen_qkv(seqlens, seqlens, H, H, 64, dtype)
        hmt = torch.tensor([0] * n_dense + [1] * n_bs + [-1] * 3,
                           dtype=torch.int32, device="cuda")
        nrow = ncol = 4  # 512 / 128
        bm = random_blockmask(2, n_bs, nrow, ncol, 0.5, "cuda", seed=7)
        # streaming heads: sink 1 block, local 2 blocks (streaming_info is
        # per-head for all H heads; non-streaming heads ignore their entry)
        sink_local = [(1, 2)] * H
        si = torch.tensor([s for sl in sink_local for s in sl],
                          dtype=torch.int32, device="cuda")
        smask = streaming_block_mask(seqlens, seqlens, H, sink_local, False, device="cuda")
        out = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, bm,
            data["max_q"], data["max_k"], 0.0,
        )
        assert out.shape == data["q"].shape and torch.isfinite(out).all()
        refs = per_seq_reference(data, hmt, bm, smask, False, dtype)
        for b, (ref32, refd, _) in enumerate(refs):
            got = out[data["cu_q"][b]:data["cu_q"][b + 1]]  # (S, H, D)
            kd, pd, ok = gate_maxdiff(got, ref32, refd, 2.0)
            assert ok, f"mixed batch{b}: kernel diff {kd} > 2x pytorch diff {pd}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_gqa(self, dtype):
        """grouped-query attention: nheads_k < nheads."""
        H, HK = 16, 4
        data = make_varlen_qkv([256], [256], H, HK, 64, dtype)
        hmt = torch.tensor([0] * 8 + [1] * 8, dtype=torch.int32, device="cuda")
        bm = random_blockmask(1, 8, 2, 2, 0.5, "cuda", seed=3)
        si = torch.zeros(2 * H, dtype=torch.int32, device="cuda")
        out = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, bm,
            data["max_q"], data["max_k"], 0.0,
        )
        assert out.shape == (256, H, 64)
        assert torch.isfinite(out).all()
        refs = per_seq_reference(data, hmt, bm, None, False, dtype)
        ref32, refd, _ = refs[0]
        kd, pd, ok = gate_maxdiff(out, ref32, refd, 2.0)
        assert ok, f"gqa: kernel diff {kd} > 2x pytorch diff {pd}"

    def test_return_attn_probs_shapes(self):
        data = make_varlen_qkv([128], [128], 4, 4, 32, torch.float16)
        hmt = torch.zeros(4, dtype=torch.int32, device="cuda")
        si = torch.zeros(8, dtype=torch.int32, device="cuda")
        # p_dropout=0 -> no S_dmask even when requested
        out, lse, sd = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, None,
            data["max_q"], data["max_k"], 0.0, return_attn_probs=True,
        )
        assert sd.numel() == 0, "p_dropout=0 must yield an empty S_dmask"
        assert out.shape == (128, 4, 32)
        # dropout>0 -> S_dmask populated (shape checked in test_dropout)
        out2, lse2, sd2 = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, None,
            data["max_q"], data["max_k"], 0.17,
            deterministic=True, return_attn_probs=True,
        )
        assert sd2 is not None and torch.isfinite(sd2.float()).all()
        # default call returns out only
        out3 = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, None,
            data["max_q"], data["max_k"], 0.0,
        )
        assert isinstance(out3, torch.Tensor)

    def test_lse_consistency(self):
        """softmax_lse matches the reference logsumexp (NATURAL-log convention).

        Verified on real card: the kernel's lse equals the natural-log
        logsumexp (diff ~1e-6), NOT the base-2 convention some FA2 builds
        use. (Reference scores use matmul — 3D batchless einsum is unreliable
        on this stack.)
        """
        data = make_varlen_qkv([128], [128], 4, 4, 64, torch.float16, seed=7)
        hmt = torch.zeros(4, dtype=torch.int32, device="cuda")
        si = torch.zeros(8, dtype=torch.int32, device="cuda")
        _, lse, _ = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, None,
            data["max_q"], data["max_k"], 0.0, return_attn_probs=True,
        )
        q = data["q"].transpose(0, 1).float()  # (H, S, D)
        k = data["k"].transpose(0, 1).float()
        scale = 1.0 / math.sqrt(64)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        ref_lse_nat = torch.logsumexp(scores, dim=-1)
        ref_lse_2 = ref_lse_nat / math.log(2.0)
        # C++ API: softmax_lse is (batch_size, num_heads, max_seqlen_q)
        assert lse.shape == (1, 4, 128)
        d2 = (lse.float() - ref_lse_2).abs().max().item()
        dn = (lse.float() - ref_lse_nat).abs().max().item()
        # natural-log convention verified on real card
        assert dn < 0.05, f"natural-log lse mismatch: {dn} (base2 diff {d2})"
        assert dn < d2, f"lse convention unexpected (nat {dn}, base2 {d2})"


class TestTokenStreamingFunc:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_streaming_plus_dense(self, dtype):
        """token_streaming_attn_func: streaming heads + dense heads, causal+exact.

        Reference: exact-streaming heads use the token-level exact-streaming
        mask (construct_exact_streaming_mask semantics, sink/local in TOKENS);
        dense heads use causal attention. Suite-verified parameters (1, 3).
        """
        H = 8
        seqlens = [512]  # single batch (varlen batching covered elsewhere)
        data = make_varlen_qkv(seqlens, seqlens, H, H, 64, dtype)
        hmt = torch.tensor([-1] * 4 + [0] * 4, dtype=torch.int32, device="cuda")
        sink_local = [(1, 3)] * H  # suite-verified exact-streaming params (tokens)
        si = torch.tensor([s for sl in sink_local for s in sl],
                          dtype=torch.int32, device="cuda")
        out = token_streaming_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si,
            data["max_q"], data["max_k"],
        )
        assert out.shape == data["q"].shape and torch.isfinite(out).all()
        S = seqlens[0]
        emask = exact_streaming_token_mask(S, S, 1, 3, "cuda")  # (S,S) token-level
        idx = torch.arange(S, device="cuda")
        causal_tok = idx[None, :] <= idx[:, None]
        token_mask = torch.zeros(H, S, S, dtype=torch.bool, device="cuda")
        token_mask[:4] = emask          # streaming heads: exact-streaming mask
        token_mask[4:] = causal_tok     # dense heads: causal
        q4 = data["q"].transpose(0, 1).float().unsqueeze(0)
        k4 = data["k"].transpose(0, 1).float().unsqueeze(0)
        v4 = data["v"].transpose(0, 1).float().unsqueeze(0)
        ref32, _, _ = naive_attn(q4, k4, v4, token_mask=token_mask.unsqueeze(0))
        ref32 = ref32[0].transpose(0, 1)  # (S, H, D)
        refd = ref32.to(dtype)
        kd, pd, ok = gate_maxdiff(out, ref32, refd, 2.0)
        assert ok, f"token-streaming: kernel diff {kd} > 2x pytorch diff {pd}"

    def test_exact_streaming_forward_only(self):
        """exact_streaming is a forward-only mode (backward asserts)."""
        data = make_varlen_qkv([128], [128], 4, 4, 32, torch.float16)
        for t in (data["q"], data["k"], data["v"]):
            t.requires_grad_(True)
        hmt = torch.full((4,), -1, dtype=torch.int32, device="cuda")
        si = torch.tensor([1, 2] * 4, dtype=torch.int32, device="cuda")
        out = token_streaming_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si, 128, 128,
        )
        assert torch.isfinite(out).all()
        with pytest.raises(Exception):
            out.sum().backward()


class TestBlockStreamingFunc:
    @pytest.mark.parametrize("dtype", DTYPES)
    def test_fwd_bwd_finite_and_reference(self, dtype):
        """block_streaming_attn_func supports backward (exact_streaming=False).

        Reference: block-level streaming mask (generate_streaming_mask
        semantics, sink/local in 128-BLOCKS) + per-token causal trim (the
        kernel trims causally on top of the block window — verified via
        v-probe). Suite-verified parameters (1, 3).
        """
        H = 8
        seqlens = [512]
        data = make_varlen_qkv(seqlens, seqlens, H, H, 64, dtype)
        for t in (data["q"], data["k"], data["v"]):
            t.requires_grad_(True)
        hmt = torch.tensor([-1] * 4 + [0] * 4, dtype=torch.int32, device="cuda")
        sink_local = [(1, 3)] * H  # suite-verified params (blocks)
        si = torch.tensor([s for sl in sink_local for s in sl],
                          dtype=torch.int32, device="cuda")
        out = block_streaming_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt, si,
            data["max_q"], data["max_k"], 0.0,
            False, None, True,
        )
        assert torch.isfinite(out).all()
        smask = streaming_block_mask(seqlens, seqlens, H, sink_local, True, device="cuda")
        refs = per_seq_reference(data, hmt, None, smask, True, dtype)
        ref32, refd, _ = refs[0]
        kd, pd, ok = gate_maxdiff(out, ref32, refd, 2.0)
        assert ok, f"block-streaming: kernel diff {kd} > 2x pytorch diff {pd}"
        out.sum().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all()
                   for t in (data["q"], data["k"], data["v"]))
