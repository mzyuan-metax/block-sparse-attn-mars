# block-sparse-attn-mars

[English](README.md)

## 1. 概述

Block-Sparse-Attention 是 FlashAttention-2.4.2 衍生的块稀疏注意力 kernel 库，支持
多种稀疏注意力模式——token 粒度 streaming、块粒度 streaming、以及带 blockmask /
局部窗口 / sink 头的块稀疏注意力——降低长上下文注意力的计算与访存带宽成本。

本仓库是其 **Mars HTHPCC（hpcc）** 原生移植版：

1. **移植性质**：深度适配而非改名——执行模型面向 Mars htcore（64-lane warp、
   原生 16x16x16 MMA）重写，自上游 NVIDIA SM80 目标（32-lane warp、16x8x16 MMA）。
2. **适配范围**：13 项覆盖 MMA 原子、warp 索引、行归约、S_dmask 写出路径、
   dropout、反向 dQ 累加、共享内存拷贝与按 head dim 的 smem 重切分
   （见 [`mars/docs/PORT-DIFF.md`](mars/docs/PORT-DIFF.md)）。
3. **上游**：[mit-han-lab/Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)（BSD-3-Clause）。
4. **许可**：保留上游许可，见 [`LICENSE`](LICENSE)。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| 0.0.2 | `main`（默认）+ `0.0.2` | 支持 | 执行模型重写（13 项）原生移植；真卡 fwd/fwdbwd 正确性套件全量通过；`mars/` 含功能测试套件与性能基线 |

## 2. 特性

**支持：**

- 块稀疏注意力前向与前向+反向（fwd / fwdbwd），head dim 32/64/128
- 稀疏模式：blockmask（密度 0 / 0.1 / 0.3 / 0.7 / 1.0）、streaming 掩码
  （token 粒度 exact-streaming 与块粒度）、sink / 局部窗口头、causal 与非 causal
  组合、varlen 批 + padding
- mha / gqa / mqa 头映射、fp16 与 bf16、dropout（前反向复现相同模式；比例与请求一致）
- 正确性判据沿用上游：`maxdiff(kernel, fp32-ref) <= 2x/3x maxdiff(pytorch-ref, fp32-ref)`

**不支持 / 已知限制：**

- exact-streaming 反向（上游限制；需梯度时用 `block_streaming_attn_func`）
- alibi 偏置（kernel 源码在，上游 0.0.2 无公开 API 入口）
- head dim 129–256（kernel 仅实例化 32/64/128）
- fp8 注意力（硬件门控；上游 0.0.2 不含）
- ragged 批大长度差异 + blockmask 存在已定界边界缺陷（KI-BSA-01）；批内长度差
  请保持在块粒度容差内
- `bert_padding.unpad_input_for_concatenated_sequences` 不可用（上游缺陷，KI-BSA-03）

明细：[`mars/reports/ops-coverage.md`](mars/reports/ops-coverage.md)、
[`mars/reports/api-coverage.md`](mars/reports/api-coverage.md)、
[`mars/docs/KNOWN-ISSUES.md`](mars/docs/KNOWN-ISSUES.md)。

## 3. 功能

- 混合头批次（varlen 布局）中的块稀疏 / streaming / dense 注意力
- dropout 的确定性前反向模式复现
- blockmask 驱动的计算跳过（CSR 编码 blockmask）
- 性能基线与块稀疏收益台账：[`mars/PERF.md`](mars/PERF.md)

**测试覆盖情况**（本项目涉及类别）：

- 算子：支持 12/16，覆盖率 75.0% —— 前向/反向 kernel、dropout、streaming、causal、
  mha/gqa/mqa、fp16/bf16、head dim 32/64/128、varlen 均真卡验证（上游套件 432 fwd +
  288 fwdbwd 复核通过；扩展抽样 4104 例通过；4 项不支持均有具体原因）
- 函数 API：支持 9/10，支持率 90.0% —— 三个公开入口 + kernel 契约辅助函数验证
  （1 项不支持：上游缺陷的 padding 辅助函数）

清单：[`mars/reports/`](mars/reports/)。可复现测试代码：[`mars/tests/`](mars/tests/)。

## 4. 提示词

```text
将 mit-han-lab/Block-Sparse-Attention 移植到 Mars HTHPCC：面向 64-lane warp 与
16x16x16 MMA 重写执行模型（13 项适配见 mars/docs/PORT-DIFF.md），离线真卡机经
cu-bridge 构建，真卡以上游正确性套件 + mars/tests/run_all.sh 验证，判据沿用上游
maxdiff(kernel, fp32-ref) <= 2x/3x maxdiff(pytorch-ref, fp32-ref)。
```

完整版与约束：[`mars/PROMPT.md`](mars/PROMPT.md)。

## 5. 编译

```bash
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE

python setup.py bdist_wheel -d dist
```

详细步骤、环境与排错：[`mars/QUICK_START.md`](mars/QUICK_START.md)。

## 6. 验证

```bash
source mars/tests/env.sh
bash mars/tests/run_all.sh
```

上游正确性套件（完整网格；既有 432/288 结论对应 `run_all.sh` 内 `-k` 子集网格）：

```bash
python -m pytest block_sparse_tests/fwd/test_correctness/full_test.py -q
python -m pytest block_sparse_tests/fwd_bwd/test_correctness/full_test.py -q
```

测试条件与逐项数据：[`AGENTS.md`](AGENTS.md) §6。

## 7. 运行（Demo）

```bash
CUDA_VISIBLE_DEVICES=1 python mars/samples/basic_blockmask/run_demo.py
```

Demo 清单：[`mars/samples/README.md`](mars/samples/README.md)。上游性能脚本（需
flash_attn 作基线对照）：`block_sparse_tests/{fwd,fwd_bwd}/test_performance/`。

## 8. Requirements

- 硬件：Mars GPU
- 软件：HTHPCC SDK ≥ 3.10.2.6（驱动与 SDK 配套）
- 关键依赖：

| 依赖 | 版本 |
|---|---|
| torch（Mars 版） | 2.13.1（平台提供） |
| Python | 3.12 |
| einops | ≥ 0.7.0 |

依赖文件：[`mars/requirements.txt`](mars/requirements.txt)；
安装脚本：[`mars/scripts/install_deps.sh`](mars/scripts/install_deps.sh)（离线感知）。

## 9. Release 情况

- tag `v0.0.2` + 预编译 wheel 附件（本地版本段承载 mars 版本标识）；见
  [Releases](../../releases) 页。
- 许可与引用：见 [`LICENSE`](LICENSE)（BSD-3-Clause，保留上游许可与版权）；
  若对您的研究有帮助，请引用原始工作。

## 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
