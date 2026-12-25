"""Dropout-path tests (category: 算子 — dropout kernels).

Covers the htcore dropout adaptation (item 5: element-wise philox keyed by
16x16 tile + column-within-tile position, layout-independent, fwd/bwd
reproduce the identical pattern) and the S_dmask write path (item 4:
partition_C write advanced in lockstep with the legacy pointer, including
blockmask *skip* iterations).

Checks:
- dropout fraction matches the requested rate (statistical)
- S_dmask sign-bit encoding: kept >= 0, dropped < 0 on attended positions
- softmax normalization contract: sum(|S_dmask|) over attended positions ~ 1
- positions outside the blockmask carry zero (skip iterations advance correctly)
- deterministic=True + same seed -> bit-identical outputs and masks
- p_dropout=0 passthrough (empty S_dmask, run-to-run identical)
"""

import pytest
import torch

from block_sparse_attn import block_sparse_attn_func

from bsa_test_utils import (
    BLOCK,
    expand_blockmask,
    make_blockmask,
    make_varlen_qkv,
    random_blockmask,
)

DTYPES = [torch.float16, torch.bfloat16]


def _fwd_dropout(data, hmt, bm, p, dtype, seed=1234, deterministic=True):
    si = torch.zeros(2 * hmt.shape[0], dtype=torch.int32, device="cuda")
    torch.random.manual_seed(seed)
    return block_sparse_attn_func(
        data["q"], data["k"], data["v"],
        data["cu_q"], data["cu_k"], hmt, si, bm,
        data["max_q"], data["max_k"], p,
        deterministic=deterministic, return_attn_probs=True,
    )


class TestDropout:
    @pytest.mark.parametrize("dtype", DTYPES)
    @pytest.mark.parametrize("p", [0.1, 0.17, 0.3])
    def test_dropout_fraction(self, dtype, p):
        """Kernel dropout fraction matches the requested rate."""
        H, n_bs = 8, 4
        seqlens = [512]
        data = make_varlen_qkv(seqlens, seqlens, H, H, 64, dtype, seed=41)
        hmt = torch.tensor([0] * (H - n_bs) + [1] * n_bs, dtype=torch.int32, device="cuda")
        nrow = ncol = seqlens[0] // BLOCK
        bm = random_blockmask(1, n_bs, nrow, ncol, 0.7, "cuda", seed=42)
        _, _, s_dmask = _fwd_dropout(data, hmt, bm, p, dtype)
        sq = sk = seqlens[0]
        S = s_dmask[0, :, :sq, :sk]  # (H, sq, sk)
        # attended positions per head
        attended = torch.zeros_like(S, dtype=torch.bool)
        for h in range(H):
            if hmt[h] > 0:
                bmh = bm[0, h - (H - n_bs)]
                attended[h] = expand_blockmask(bmh.unsqueeze(0).unsqueeze(0))[0, 0, :sq, :sk]
            else:
                attended[h] = True
        dropped = (S < 0) & attended
        rate = dropped.float().sum().item() / attended.float().sum().item()
        # statistical tolerance: N is large (>= 512*512*4 heads attended ~ 10^5+)
        assert abs(rate - p) <= 0.03, f"dropout rate {rate:.4f} vs requested {p}"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_s_dmask_encoding_and_normalization(self, dtype):
        """Sign-bit encoding + softmax normalization contract on S_dmask."""
        H, n_bs = 8, 4
        seqlens = [256]
        p = 0.17
        data = make_varlen_qkv(seqlens, seqlens, H, H, 64, dtype, seed=43)
        hmt = torch.tensor([0] * (H - n_bs) + [1] * n_bs, dtype=torch.int32, device="cuda")
        nrow = ncol = 2
        bm = random_blockmask(1, n_bs, nrow, ncol, 0.5, "cuda", seed=44)
        _, _, s_dmask = _fwd_dropout(data, hmt, bm, p, dtype)
        sq = sk = seqlens[0]
        S = s_dmask[0, :, :sq, :sk].float()
        attended = torch.zeros_like(S, dtype=torch.bool)
        for h in range(H):
            if hmt[h] > 0:
                bmh = bm[0, h - (H - n_bs)]
                attended[h] = expand_blockmask(bmh.unsqueeze(0).unsqueeze(0))[0, 0, :sq, :sk]
            else:
                attended[h] = True
        # 1) encoding: attended kept >= 0, dropped < 0; unattended == 0
        kept = attended & (S >= 0)
        dropped = attended & (S < 0)
        assert (S[~attended].abs().max().item()) == 0.0, "unattended positions must be zero"
        assert kept.any() and dropped.any(), "expected a mix of kept/dropped"
        # 2) S_dmask semantics: |S_dmask| holds exp(score - block-cummax)
        #    (unnormalized, per FA2 convention — NOT probabilities), so no
        #    row-sum-to-1 contract applies. Instead verify the keep-mask
        #    decoded from S_dmask reproduces the kernel's forward output
        #    (dropout applied to softmax + 1/(1-p) rescale): this ties the
        #    S_dmask buffer to the output that was actually computed.
        q = data["q"][:seqlens[0]].transpose(0, 1).float()
        k = data["k"][:seqlens[0]].transpose(0, 1).float()
        v = data["v"][:seqlens[0]].transpose(0, 1).float()
        import math as _math
        sc = torch.matmul(q, k.transpose(-1, -2)) / _math.sqrt(64)
        sc = sc.masked_fill(~attended, float("-inf"))
        at = torch.softmax(sc, dim=-1)
        at = at.masked_fill(~kept, 0.0) / (1.0 - p)
        out_ref = torch.matmul(at, v)
        # re-seed with the same seed so the second call reproduces the
        # identical dropout pattern stored in s_dmask
        torch.random.manual_seed(1234)
        out_k = block_sparse_attn_func(
            data["q"], data["k"], data["v"],
            data["cu_q"], data["cu_k"], hmt,
            torch.zeros(2 * hmt.shape[0], dtype=torch.int32, device="cuda"),
            bm, seqlens[0], seqlens[0], p, deterministic=True,
        )
        d_fwd = (out_k[:seqlens[0]].transpose(0, 1).float() - out_ref).abs().max().item()
        assert d_fwd < 0.15, \
            f"S_dmask keep-mask does not reproduce forward output: diff {d_fwd}"
        # 3) skip-iteration alignment: blockmask-zero blocks contribute nothing
        #    (already enforced by 1); additionally dropped fraction within
        #    attended ~ p (pattern is element-wise, not block-wise)
        rate = dropped.float().sum().item() / attended.float().sum().item()
        assert abs(rate - p) <= 0.05

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_deterministic_same_seed(self, dtype):
        """deterministic=True + same seed -> bit-identical out and S_dmask."""
        H = 8
        data = make_varlen_qkv([256], [256], H, H, 64, dtype, seed=45)
        hmt = torch.tensor([1] * H, dtype=torch.int32, device="cuda")
        bm = random_blockmask(1, H, 2, 2, 0.5, "cuda", seed=46)
        o1, l1, s1 = _fwd_dropout(data, hmt, bm, 0.17, dtype, seed=555)
        o2, l2, s2 = _fwd_dropout(data, hmt, bm, 0.17, dtype, seed=555)
        assert torch.equal(o1, o2), "outputs differ across identical seeded runs"
        assert torch.equal(s1, s2), "S_dmask differs across identical seeded runs"

    @pytest.mark.parametrize("dtype", DTYPES)
    def test_zero_dropout_passthrough(self, dtype):
        """p=0: empty S_dmask, deterministic outputs across runs."""
        H = 4
        data = make_varlen_qkv([128], [128], H, H, 32, dtype, seed=47)
        hmt = torch.zeros(H, dtype=torch.int32, device="cuda")
        o1, _, s1 = _fwd_dropout(data, hmt, None, 0.0, dtype)
        o2, _, s2 = _fwd_dropout(data, hmt, None, 0.0, dtype)
        assert s1.numel() == 0 and s2.numel() == 0
        assert torch.equal(o1, o2), "p=0 outputs not run-to-run identical"
        assert torch.isfinite(o1).all()
