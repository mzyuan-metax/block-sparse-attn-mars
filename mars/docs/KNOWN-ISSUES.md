# KNOWN-ISSUES —— 已知问题与规避

> 与「不支持项」（能力缺口，见 mars/reports/ 四态清单）分列。
> 状态：待深挖 / 已规避 / 已转支持。

## KI-BSA-01 ragged 批 + blockmask 列越界 → 前向/反向结果错误（待深挖）

- **现象**：varlen 批内各序列长度差异大（如 256 vs 512）且 blockmask 按 max_seqlen
  取整尺寸构建时，较短序列的 q 行块若掩码指向 ≥ 其 actual_seqlen 的列块，输出错误：
  受影响的行**丢失最低索引的注意列块**（v 探针实证：kernel 关注集合 = 块窗口去掉
  最低列块，如期望 {0,1} 实际 {1}）。前向与反向（dq/dk/dv）同受影响。
- **根因（定位）**：`fwdBlockmask` 的 `max_block_idx = ceil_div(actual_seqlen_k,
  n_block_dim) * col_factor` 以 actual_seqlen 限制 CSR 位置扫描；当批短于 blockmask
  列维度时，降序列尾部的 CSR 条目（最低列块）不被访问。`bwdBlockmask` 同构
  （actual_seqlen_q 维度），行为一致。
- **边界**：上游套件的 padding 模式仅让长度在 max 的 20 token 内浮动
  （`generate_random_padding_mask` mode="random"），故既有 432/288 网格不触发；
  批内等长或长度差 ≤ ~20 token 不触发。
- **规避**：ragged 批 + blockmask 时，保证各序列长度差在块粒度（128）容差内，
  或按批内最长序列对齐；纯 dense 头 ragged 批不受影响（已验证批独立等价）。
- **复现**：`mars/tests/test_numerics.py::TestKnownBoundary::test_known_boundary_ragged_blockmask`
  （xfail，修复后应转 PASS）。
- **影响版本**：0.0.2（上游迭代器逻辑继承；是否上游同病待 NVIDIA 侧对照——
   air-gapped 无法对照，标记待深挖）。
- **状态**：待深挖（初判：上游迭代器位置上限与掩码列维度不匹配的继承缺陷；
  修复方向 = max_block_idx 改用 blockmask 列维度或 CSR 实际长度，需全量回归）。

## KI-BSA-02 torch.einsum 3D（无批）操作数在 hpcc 后端结果错误（平台级，已规避）

- **现象**：`torch.einsum("hqs,hkd->hsd", at, v)`（3D 无批操作数，fp32，
  (8,203,203)@(8,203,64)）在 GPU 上返回数学不可能的结果（|out| 超 max|v| 达 17 倍）；
  同输入 `torch.matmul`/`torch.bmm`/4D einsum（"bhqk,bhkd->bhqd"）/CPU einsum 均正确。
  4D einsum 在 256–4096 seqlen 全shape 扫描正确。
- **根因**：hpcc 后端 einsum 的 3D 无批路径缺陷（平台级，非本项目 kernel）。
- **规避**：本项目测试参考实现一律用 matmul/bmm 或 4D einsum（mars/tests 已固化，
  代码内有注释）。**kernel 本身不受影响**（cute/MMA 路径，不经 torch.einsum）。
- **影响版本**：torch 2.13.1+hpcc3.10.2.6 栈（平台级）。
- **状态**：已规避（测试侧）；平台级已记录，反哺目标见 PORT-HISTORY「反哺去向」。

## KI-BSA-03 bert_padding.unpad_input_for_concatenated_sequences 不可用（上游缺陷，不修）

- **现象**：tensor 入参 → `TypeError: len() of a 0-d tensor`；list 入参 →
  `AttributeError: 'list' object has no attribute 'sum'`。两种入参形态均崩溃。
- **根因**：上游 bert_padding.py 实现缺陷（签名/实现不匹配）。移植未改动该文件
  （移植保真，不修上游缺陷）。
- **规避**：使用 `unpad_input`/`pad_input`（已验证可用）。
- **影响版本**：0.0.2（上游）。
- **状态**：已定界（上游缺陷，不修；API 清单记「不支持」）。

## KI-BSA-04 exact_streaming 仅前向（上游限制，文档化）

- **现象**：`token_streaming_attn_func`（exact_streaming=True）反向触发
  `assert not ctx.exact_streaming, "Exact streaming not supported in backward pass"`。
- **根因**：上游限制（反向未实现 exact streaming）。
- **规避**：需要反向时用 `block_streaming_attn_func`（exact_streaming=False，
  已验证前向 + 反向 + dropout）。
- **影响版本**：0.0.2（上游）。
- **状态**：已定界（上游限制；测试 `test_exact_streaming_forward_only` 固化行为）。

## 备注：streaming 窗口语义的参数边界（勘察记录，非缺陷定论）

勘察中发现 streaming 窗口语义存在参数依赖的细节：非 exact 路径 streaming_info
以 128-块为单位、exact 路径以 token 为单位（exact 的 local 另有 +2 块裕量）；
causal 时 kernel 在块级窗口上叠加逐 token causal 裁剪（v 探针实证）。套件验证
参数（非 exact (1,3) 块、exact (1,3)/(64,256) token）下 kernel 与套件参考一致；
非套件参数（如非 exact causal (1,2)）曾出现参考不匹配——未定界为缺陷（参考实现
本身亦待校准），mars/tests 统一采用套件验证参数。待深挖条件：streaming 参数
语义的完整契约文档 + 参数矩阵对拍。
