# 算子覆盖清单（四态）

> block-sparse-attn-mars 0.0.2 → Mars HTHPCC。判据：上游门控
> `maxdiff(kernel, fp32-ref) <= 2×/3× maxdiff(pytorch-ref, fp32-ref)`。
> 验证基线：2026-12-17/18 首版（432+288）；2026-12-25 复核 + 扩展抽样 + mars/tests 闭环。

**覆盖率：12/16 = 75.0%**（支持 12 + 不支持 4；「初判不支持」0 项不计入分母）

## 支持（✅ 12 项）

| # | 算子/能力 | 验证方式与结果 |
|---|---|---|
| 1 | 前向块稀疏注意力（blockmask 头；稀疏度 0/0.1/0.3/0.7/1.0） | 432 fwd 用例（2026-12-25 复跑通过）+ mars/tests 图案对拍（对角/随机/全 skip） |
| 2 | 前向 streaming——token 粒度（exact_streaming，causal） | 432（sink1/local3、sink64/local256 扩展 720 例）+ v 探针语义实证 + mars/tests token 级掩码对拍 |
| 3 | 前向 streaming——块粒度（非 exact，causal/非 causal） | 432（(T,F)/(F,F) 组合）+ mars/tests 块级掩码 + 逐 token causal 裁剪对拍 |
| 4 | 前向 causal 掩码 | 432 + mars/tests test_causal（全 head dim） |
| 5 | 前向 dropout（p=0.1/0.17/0.3） | 432（p=0.17）+ mars/tests（比例统计 ±0.03、确定性位精确、S_dmask 符号位/归一化契约） |
| 6 | 反向 dq/dk/dv（block-sparse + dense + streaming 头） | 288 fwdbwd（复跑通过）+ mars/tests test_backward（3× 门控，全 head dim） |
| 7 | 反向 dropout（fwd/bwd 模式复现） | 288（p=0.17）+ mars/tests（S_dmask 解码 keep-mask 喂参考，3× 门控） |
| 8 | mha/gqa/mqa 头映射 | 432/288（mha/gqa）+ 扩展抽样 E1（mqa 216/144 例通过） |
| 9 | fp16/bf16 | 全部套件双 dtype |
| 10 | head dim 32/64/128 | 全部套件 + `_get_block_size` htcore tile 契约测试（128,64 / 64,64 / 32,64） |
| 11 | varlen 批 + padding | 套件 padding 模式（长度浮动 ≤20）+ mars/tests 批独立等价（dense 路径位精确）；**blockmask 路径大长度差异边界见 KI-BSA-01** |
| 12 | sink/local 窗口头（1/3、64/256） | 432 + 扩展 E4（720 例） |

## 不支持（❌ 4 项，原因具体）

| # | 项 | 不支持原因 |
|---|---|---|
| 1 | exact_streaming 反向 | 上游未实现：`assert not ctx.exact_streaming, "Exact streaming not supported in backward pass"`（有意保留上游行为；需反向时用 block_streaming_attn_func） |
| 2 | alibi 偏置 | API 未暴露：kernel 源码含 alibi 头文件，但 `block_sparse_attn_func` 无 alibi 入口（上游 0.0.2 接口即如此） |
| 3 | head dim 129–256 | kernel 未实例化：0.0.2 仅提供 hdim32/64/128 内核（`_get_block_size` 有 ≤256 分支但无对应 .cu 实例） |
| 4 | fp8 注意力 | 硬件门控：fp8 attention 需 htcore1600 系列（当前 Mars GPU 为 htcore1000）；上游 0.0.2 亦不含 fp8 路径 |

## 初判不支持（⏳ 待深挖）

无。（KI-BSA-01 为「支持」项的边界缺陷，登记于 `mars/docs/KNOWN-ISSUES.md`，
不改变第 1/6 项的支持状态——边界内验证通过，边界外行为已定界并复现。）

## 转支持（⬆️）

无。
