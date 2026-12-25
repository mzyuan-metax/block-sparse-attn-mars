"""Shared helpers for the block-sparse-attn-mars functional tests.

Everything here is self-contained (no import from block_sparse_tests/) so the
suite stays reproducible on its own. The reference implementations mirror the
upstream correctness-suite semantics:

- blockmask convention: ``True`` = block is attended (kernel skips ``False``
  blocks; ``convert_blockmask`` in the interface encodes 0 = skip).
- blockmask granularity is 128x128 tokens, independent of the kernel's
  internal htcore tile sizes (``_get_block_size``).
- correctness gate (upstream): ``maxdiff(kernel, fp32-ref) <= mult *
  maxdiff(pytorch-ref-in-kernel-dtype, fp32-ref)`` with mult=2 (fwd) / 3
  (dq/dk/dv). The pytorch reference is run in the kernel dtype so the gate is
  dtype-consistent (fp16 and bf16 alike).
"""

import math

import torch

BLOCK = 128  # blockmask granularity (tokens), matches the upstream suites


# --------------------------------------------------------------------------
# references
# --------------------------------------------------------------------------

def naive_attn(q, k, v, token_mask=None, causal=False, scale=None):
    """Naive attention reference.

    q, k, v: (B, H, S, D) same dtype. token_mask: (B, H, Sq, Sk) bool,
    True = attend. causal: additive causal mask (assumes Sq == Sk).
    Returns (out, weights, lse_natural) with out/weights in input dtype,
    lse in fp32 natural log.
    """
    B, H, S, D = q.shape
    Sk = k.shape[2]
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale
    if causal:
        idx_q = torch.arange(S, device=q.device)[:, None]
        idx_k = torch.arange(Sk, device=q.device)[None, :]
        causal_mask = idx_k > idx_q + (Sk - S)
        scores = scores.masked_fill(causal_mask, float("-inf"))
    if token_mask is not None:
        scores = scores.masked_fill(~token_mask, float("-inf"))
    lse = torch.logsumexp(scores.float(), dim=-1)
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", weights, v)
    return out, weights, lse


def gate_maxdiff(out_kernel, ref_fp32, ref_dtype, mult):
    """Upstream-style gate. Returns (kernel_diff, pytorch_diff, passed)."""
    kd = (out_kernel.float() - ref_fp32.float()).abs().max().item()
    pd = (ref_dtype.float() - ref_fp32.float()).abs().max().item()
    if pd == 0.0:
        # pytorch reference exactly matches fp32 here; fall back to an
        # absolute floor so the gate stays meaningful.
        return kd, pd, kd <= 1e-3
    return kd, pd, kd <= mult * pd


# --------------------------------------------------------------------------
# mask construction
# --------------------------------------------------------------------------

def expand_blockmask(blockmask, block=BLOCK):
    """(B, H, nrow, ncol) bool -> (B, H, nrow*block, ncol*block) bool."""
    return blockmask.repeat_interleave(block, dim=-2).repeat_interleave(block, dim=-1)


def make_blockmask(batch, heads, nrow, ncol, pattern, device):
    """Build a blockmask from a pattern callable pattern(i, j) -> bool."""
    ii = torch.arange(nrow, device=device)[:, None]
    jj = torch.arange(ncol, device=device)[None, :]
    base = pattern(ii, jj)  # (nrow, ncol) or broadcastable
    return base.unsqueeze(0).expand(batch, heads, nrow, ncol).contiguous()


def random_blockmask(batch, heads, nrow, ncol, density, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    m = torch.rand(batch, heads, nrow, ncol, generator=g) < density
    # guarantee at least one attended block per row (kernel/reference both
    # produce defined outputs then; all-skip rows are tested separately)
    m[..., 0] = True
    return m.to(device)


def exact_streaming_token_mask(sq, sk, sink_size, local_size, device="cuda"):
    """Token-level exact-streaming mask (True = attend).

    Mirrors block_sparse_tests' construct_exact_streaming_mask semantics:
    attend iff col <= min(row + sk - sq, sk)  (causal, bottom-right aligned)
    AND (col >= row + sk - sq - (local_size - 1)  (recent window, in tokens)
         OR col < sink_size).  sink_size/local_size are TOKEN counts here.
    Returns (sq, sk) bool.
    """
    row = torch.arange(sq, device=device)[:, None]
    col = torch.arange(sk, device=device)[None, :]
    causal_ok = col <= (row + (sk - sq)).clamp(max=sk)
    recent = col >= row + sk - sq - (local_size - 1)
    sink = col < sink_size
    return causal_ok & (recent | sink)


def streaming_block_mask(seqlens_q, seqlens_k, nheads, sink_local, causal,
                         block=BLOCK, device="cuda"):
    """Block-level streaming mask (sink + local-window heads).

    Mirrors block_sparse_tests' generate_streaming_mask semantics:
    for row block i, attend columns [max_row - local, max_row) and
    [0, sink). With causal, rows start at start_row = max((aq-ak)//block, 0)
    and max_row advances with the causal diagonal. Returns (B, H, nrow, ncol).
    """
    B = len(seqlens_q)
    nrow = max((s + block - 1) // block for s in seqlens_q)
    ncol = max((s + block - 1) // block for s in seqlens_k)
    mask = torch.zeros(B, nheads, nrow, ncol, dtype=torch.bool, device=device)
    for b in range(B):
        aq, ak = seqlens_q[b], seqlens_k[b]
        start_row = max((aq - ak) // block, 0) if causal else 0
        for h in range(nheads):
            sink_blk, local_blk = sink_local[h]
            for i in range(start_row, nrow):
                if causal:
                    max_row_blk = ((max(ak - aq, 0) + block - 1) // block) + 1 + i - start_row
                else:
                    max_row_blk = ncol
                lo = max(min(max_row_blk - local_blk, ncol), 0)
                hi = min(max_row_blk, ncol)
                mask[b, h, i, lo:hi] = True
                mask[b, h, i, : min(sink_blk, ncol)] = True
    return mask


# --------------------------------------------------------------------------
# varlen helpers
# --------------------------------------------------------------------------

def make_varlen_qkv(seqlens_q, seqlens_k, nheads, nheads_k, dim, dtype,
                    device="cuda", seed=42):
    """Build unpadded varlen q/k/v + cu_seqlens. Returns dict."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    tq = sum(seqlens_q)
    tk = sum(seqlens_k)
    q = torch.randn(tq, nheads, dim, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    k = torch.randn(tk, nheads_k, dim, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    v = torch.randn(tk, nheads_k, dim, generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    cu_q = torch.tensor([0] + list(torch.tensor(seqlens_q).cumsum(0)), dtype=torch.int32, device=device)
    cu_k = torch.tensor([0] + list(torch.tensor(seqlens_k).cumsum(0)), dtype=torch.int32, device=device)
    return {
        "q": q, "k": k, "v": v,
        "cu_q": cu_q, "cu_k": cu_k,
        "max_q": max(seqlens_q), "max_k": max(seqlens_k),
    }


def slice_sequence(t, cu, b):
    return t[cu[b]:cu[b + 1]]


def per_seq_reference(data, head_mask_type, base_blockmask, streaming_masks,
                      causal, dtype_ref):
    """Compute the fp32 (and dtype-matched) reference per varlen sequence.

    head_mask_type: (H,) int — 0 dense, 1 block-sparse, -1 streaming.
    base_blockmask: (B, n_bs, nrow, ncol) bool — block-sparse head masks
    (causal-awareness must be baked in by the caller, as the kernel ANDs
    the blockmask with the causal mask).
    streaming_masks: (B, H, nrow, ncol) bool — streaming head masks
    (only heads with head_mask_type == -1 are consulted).

    Dense heads get the bottom-right-aligned causal token mask when
    ``causal`` is set; block-sparse/streaming heads use their (already
    causal-aware) blockmask expanded to token level. Rows with no attended
    token produce zero output (matching kernel/reference softmax→fill-0
    behaviour). Returns list per batch of (out_fp32 (S,H,D), out_dtype, lse (H,S)).
    """
    from block_sparse_attn.block_sparse_attn_interface import replace_ones_with_count

    # interface variant returns (tensor, ones_num)
    hmt, _n = replace_ones_with_count(head_mask_type.clone())
    results = []
    B = len(data["cu_q"]) - 1
    for b in range(B):
        sq = int(data["cu_q"][b + 1] - data["cu_q"][b])
        sk = int(data["cu_k"][b + 1] - data["cu_k"][b])
        q = slice_sequence(data["q"], data["cu_q"], b).transpose(0, 1).float()  # (H, Sq, D)
        k = slice_sequence(data["k"], data["cu_k"], b).transpose(0, 1).float()
        v = slice_sequence(data["v"], data["cu_k"], b).transpose(0, 1).float()
        if k.shape[0] != q.shape[0]:
            g = q.shape[0] // k.shape[0]
            k = k.repeat_interleave(g, dim=0)
            v = v.repeat_interleave(g, dim=0)
        H = q.shape[0]
        nrow = (sq + BLOCK - 1) // BLOCK
        ncol = (sk + BLOCK - 1) // BLOCK
        token_mask = torch.zeros(H, sq, sk, dtype=torch.bool, device=q.device)
        idx_q = torch.arange(sq, device=q.device)[:, None]
        idx_k = torch.arange(sk, device=q.device)[None, :]
        causal_tok = idx_k <= idx_q + (sk - sq)  # bottom-right aligned
        for h in range(H):
            t = int(hmt[h])
            if t == 0:
                token_mask[h] = causal_tok if causal else True
            elif t > 0:
                bm = base_blockmask[b, t - 1, :nrow, :ncol]
                token_mask[h] = expand_blockmask(bm.unsqueeze(0).unsqueeze(0))[0, 0, :sq, :sk]
                if causal:
                    token_mask[h] &= causal_tok
            else:
                bm = streaming_masks[b, h, :nrow, :ncol]
                token_mask[h] = expand_blockmask(bm.unsqueeze(0).unsqueeze(0))[0, 0, :sq, :sk]
                if causal:
                    # the kernel applies per-token causal trimming ON TOP of
                    # the block-level streaming window (verified via v-probe:
                    # attended-mean values match window ∧ causal-trim exactly)
                    token_mask[h] &= causal_tok
        out, weights, lse = naive_attn(
            q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
            token_mask=token_mask.unsqueeze(0), causal=False,
        )
        # all-skipped rows: kernel emits zeros; mirror that (avoid NaN)
        empty_rows = ~token_mask.any(dim=-1)  # (H, Sq)
        out[0][empty_rows] = 0.0
        out_d = out.to(dtype_ref)
        out_d[0][empty_rows] = 0.0
        results.append((out[0].transpose(0, 1), out_d[0].transpose(0, 1), lse[0]))
    return results
