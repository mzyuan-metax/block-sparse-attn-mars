# block-sparse-attn-mars

## 概述

Block-Sparse-Attention 是 FlashAttention-2 衍生的块稀疏注意力 kernel 库，提供 streaming
token/块粒度、blockmask、局部窗口、sink 头等多种稀疏注意力计算模式（fp16/bf16，mha/gqa）。
本仓库是其 Mars HTHPCC（hpcc）原生移植版：不止命名迁移，而是完成执行模型适配
（MMA 原子、64-lane warp 索引、行归约、smem 重切 tile），并已在真实 Mars GPU 上完成
编译与功能验证。

> 上游源：[mit-han-lab/Block-Sparse-Attention](https://github.com/mit-han-lab/Block-Sparse-Attention)（BSD-3-Clause）。
> **Mars 版本**：`block-sparse-attn0.0.2-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- 块稀疏注意力前向与前向+反向（fwd/fwdbwd），head dim 32/64/128
- 稀疏模式：blockmask（0/0.3/1.0 密度）、streaming + exact-streaming 掩码、
  sink/local window 头、causal/local 组合、varlen padding
- mha 与 gqa、fp16 与 bf16、dropout（前反向模式复现一致）
- 正确性判据沿用上游门（kernel vs fp32 参考 ≤ 2×/3× pytorch 参考偏差），真卡全量通过

**不支持 / 已知限制**：
- cp.async 异步拷贝在 SDK 中为同步模拟（无异步加速；fence/wait 退化为空操作）
- ldmatrix（LDSM）以通用 copy 替代（SDK 模拟仅覆盖 64-lane warp 的部分 lane）
- 共享内存每 block 64KB 上限，fwd/bwd tile 按 head dim 重切（详见 AGENTS.md）

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `0.0.2`（默认） | 0.0.2 | 当前版本线：上游 0.0.2 原生移植，真卡 fwd/fwdbwd 全量验证 |
| `main` | 0.0.2 | 主分支（与 `0.0.2` 同一版本线） |

## 编译

前置条件：HPCC SDK（`htcc` + `tools/cu-bridge`）、Mars 版 PyTorch（Python venv）；
完整环境与包装目录见 AGENTS.md。

```bash
export BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE
python setup.py bdist_wheel -d dist
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python block_sparse_tests/fwd/full_test.py
python block_sparse_tests/fwdbwd/full_test.py
```

测试条件：Mars GPU 真卡（需 export `HPCC_PATH`，torch 的 hpcc 集成依赖它）；
上游裁剪正确性套件全量通过；逐项测试数据在 [AGENTS.md](AGENTS.md)。

## 运行

部署、Demo、模型与算子性能信息见 [AGENTS.md](AGENTS.md)。

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（BSD-3-Clause，保留上游许可与版权）；
若对您的研究有帮助，请引用原始工作。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.