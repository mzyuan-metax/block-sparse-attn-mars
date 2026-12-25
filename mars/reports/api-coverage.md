# 函数 API 覆盖清单（四态）

> block-sparse-attn-mars 0.0.2 公开 API 面（`block_sparse_attn` 包）。
> 验证基线：2026-12-25 mars/tests（test_api_surface 24 例 + 跨套件调用面）。

**支持率：9/10 = 90.0%**（支持 9 + 不支持 1；「初判不支持」0 项不计入分母）

## 支持（✅ 9 项）

| # | API | 说明与验证 |
|---|---|---|
| 1 | `block_sparse_attn_func` | 主入口：dense/block-sparse/streaming 混合头、varlen、blockmask、streaming_info、dropout、causal、exact_streaming、return_attn_probs。24 例中 12 例直接覆盖 + 上游 720 例调用面 |
| 2 | `token_streaming_attn_func` | token 粒度 streaming（causal+exact，仅前向）。对拍通过（token 级掩码参考）；前向-only 行为固化（test_exact_streaming_forward_only） |
| 3 | `block_streaming_attn_func` | 块粒度 streaming（非 exact，前向+反向+dropout）。对拍通过 + 梯度有限性 |
| 4 | `_get_block_size` | htcore tile 契约：hdim≤32→(128,64)、≤64→(64,64)、≤128→(32,64)；与 dropout/causal 无关；>256 断言。契约测试 4 例 |
| 5 | `convert_blockmask` / `convert_blockmask_row_reverse` / `convert_blockmask_col_reverse` | blockmask→kernel CSR 编码（0=skip；首/末非零位编码）。形状/dtype/计数一致性测试 + 全 kernel 调用面验证 |
| 6 | `replace_ones_with_count` | 头类型 1→块掩码索引计数转换（接口内部使用）。经全部块稀疏调用面验证 |
| 7 | `maybe_contiguous` / `round_multiple` | 接口工具函数。直接探针验证 |
| 8 | `bert_padding.unpad_input` / `pad_input` | varlen 预处理往返（unpad→pad 位精确还原）。往返测试 |
| 9 | 返回值契约 | 默认返回 `out`；`return_attn_probs=True` → `(out, lse, S_dmask)`；p=0 时 S_dmask 为空张量；**lse 为自然对数 logsumexp**（shape (B,H,max_seqlen_q)，真卡实证 nat diff ~1e-6，非 base-2）；**S_dmask = exp(score−block-cummax) 符号位编码**（≥0 保留 / <0 丢弃，非概率值）。契约测试 3 例 |

## 不支持（❌ 1 项，原因具体）

| # | API | 不支持原因 |
|---|---|---|
| 1 | `bert_padding.unpad_input_for_concatenated_sequences` | 上游缺陷：tensor 入参 → `TypeError: len() of a 0-d tensor`；list 入参 → `AttributeError: 'list' object has no attribute 'sum'`。移植未改动该文件（保真）；替代用 `unpad_input`/`pad_input`（KI-BSA-03） |

## 初判不支持（⏳ 待深挖）

无。

## 转支持（⬆️）

无。

## 备注

- `block_sparse_attn.utils`（benchmark_forward 等）为内部测试工具（Tri Dao 系
  flash-attn utils 衍生），不计入公开 API 面。
- `BlockSparseAttnFunc`（autograd Function）为内部实现，经三个公开入口覆盖。
