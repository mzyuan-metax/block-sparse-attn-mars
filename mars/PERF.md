# PERF —— 性能基准与优化台账

> 口径（§6A.15）：第一基线 = 同栈同 shape/dtype 实测；基线不是上限。
> 原始数据：`mars/benchmarks/bench_bsa_results.csv`；脚本：`mars/benchmarks/bench_bsa.py`。

## 1. 测量条件

- 真机 Mars GPU（fp16，钉单卡 + flock 排队；CUDA events 计时，warmup 3 + 10 次取中位）
- torch 2.13.1+torch2.13.1-hpcc3.10.2.6；SDK 3.10.2.6
- 对照：`flash_attn_varlen_func`（FlashAttention-2 Mars 移植，同栈 dense 参照）；
  `torch.nn.functional.scaled_dot_product_attention`（框架原生；本栈回退 math 后端）
- 测量日期：2026-12-25

## 2. 前向基准（B×S×H×D，blockmask 128×128 粒度）

| B | S | H | D | BSA 密度1.0 | BSA 密度0.3 | BSA 密度0.1 | FA2 | SDPA | 0.3 收益 | 0.1 收益 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 8 | 64 | 0.662 ms | 0.551 ms | 0.429 ms | 0.101 ms | 0.075 ms | 1.20× | 1.54× |
| 1 | 2048 | 8 | 64 | 1.447 ms | 0.786 ms | 0.643 ms | 0.235 ms | 0.176 ms | 1.84× | 2.25× |
| 2 | 1024 | 16 | 128 | 1.509 ms | 1.056 ms | 0.792 ms | 0.260 ms | 0.194 ms | 1.43× | 1.91× |
| 1 | 4096 | 8 | 64 | 4.214 ms | 1.743 ms | 0.997 ms | 0.483 ms | 0.434 ms | 2.42× | 4.22× |

（收益 = BSA 密度1.0 耗时 / BSA 对应密度耗时；单位 ms，中位数）

## 3. 结论

**块稀疏收益（如实记录）**：

- 稀疏收益真实且随稀疏度、序列长度扩大：密度 0.3 → 1.20–2.42×，密度 0.1 → 1.54–4.22×
  （相对密度 1.0）；S=4096 时密度 0.1 达 4.22×。符合「跳过块计算」的预期方向。
- 密度 1.0（全块参与）下 BSA 比同栈 FA2 慢 4.4–8.8×：块掩码迭代机制（CSR 位置扫描、
  skip 迭代）+ 64KB smem/block 上限导致的重切分小 tile（hdim64 fwd 64×64，NVIDIA 原
  128×128 需 ~128KB）共同构成开销。
- 密度 0.1 时 BSA 与 FA2 的差距收窄到 2.1–6.6×（S=4096：0.997 vs 0.483 = 2.06×）。

**HCFLASH 对照说明**：SDK 原生 HCFLASH（libhcFlashAttn.so）经 flash-attn-3-mars 的
ctypes 绑定可用（真机另有 venv-fa3-hcflash 环境）；本基线用同 venv 的 FA2 移植作
同栈参照（环境一致、可直接对照）。HCFLASH 级对照属跨环境比较（环境变量口径不同），
如需纳入台账应在 fa3-hcflash 环境单独实测后补记——不在本功能测试会话范围内虚构。

## 4. 基线不是上限：优化空间评估

| 优化项 | 依托平台特性 | 预期 | 状态 |
|---|---|---|---|
| host dispatch 调优（config selector + per-shape 表 + grid 布局） | htcore1000 注意力实测模式（前向 tile m64n64→m128n64 峰值 +38%、grid 顺序 +9%、反向 +12–36%，见 gpu-specs §14 模式） | 密度1.0 路径显著 | **待评估**（功能测试会话未实施；属阶段 5 平台特性优化） |
| blockmask CSR 存储优化（上游 TODO：降峰值显存） | — | 显存/带宽 | 上游已知 TODO |
| cp.async 异步化 | SDK 当前为同步仿真（Has_cp_async=false），fence/wait 退化 no-op | 受 SDK 能力门控 | SDK 升级后复核 |
| hdim32 反向 kBlockM=128 保持 | 64KB smem 约束下的正确性前提 | 正确性（非性能） | 已固化（PORT-DIFF 第 9 项 + 回归测试） |

**判断依据**：密度 1.0 路径与 FA2 的 4–9× 差距主要来自重切分小 tile 与块掩码机制，
host dispatch 调优（不改 device kernel）是首要候选；确无空间前不得以「对齐基线」收尾。
回退条件：若 per-shape 表在 ragged 长度下方位不一致，则按固定 shape 档回退默认 config。

## 5. 平台特性优化台账

| 优化项 | 平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交/技能 |
|---|---|---|---|---|---|---|
| （本会话为功能测试闭环，未实施性能优化；台账待阶段 5 填写） | — | — | — | — | — | — |
