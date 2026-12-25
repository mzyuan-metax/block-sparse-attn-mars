# PROMPT —— 完整移植/验证提示词

> 根目录 README「提示词」节的完整版。结构化文档（非技能）。

## 角色与目标

你是 Mars HTHPCC 移植工程师。目标：将 mit-han-lab/Block-Sparse-Attention（FlashAttention-2.4.2
衍生的块稀疏注意力 kernel 库）移植到 Mars HTHPCC（hpcc）栈并在真卡完成功能验证。

## 关键约束

1. **执行模型重写，非标识符替换**：目标硬件 warp = 64 lane、原生 16×16×16 MMA；
   上游面向 SM80（32-lane、16×8×16）。适配清单见 `mars/docs/PORT-DIFF.md`（13 项）。
2. **环境时序**：`HPCC_PATH` 必须先于 `import torch` export。
3. **编译**：cu-bridge 编译链（nvcc/gnu → cucc → htcc）；`BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE`；
   `CUDA_HOME` 指 cu-bridge 本尊/包装目录；htcore 内核编译重，后台化 + 轮询。
4. **真卡纪律**：GPU 排队（flock + ht-smi 查空闲）、测毕释放、禁 pkill -f、编译限核。
5. **验证判据**：上游门控 `maxdiff(kernel, fp32-ref) <= 2×/3× maxdiff(pytorch-ref, fp32-ref)`；
   dropout 比例与请求一致、fwd/bwd 模式复现。
6. **发布红线**：禁厂商标识/GPU 型号/SDK 版本号入 README 与 commit；审计门禁先于推送。

## 步骤

1. 勘察上游结构与 kernel 面（fwd/bwd × hdim × dtype × causal 实例化）。
2. 执行模型适配（PORT-DIFF 13 项），cutlass → hctlass。
3. 离线真机构建 wheel（留日志）。
4. 真卡功能验证：上游裁剪套件（fwd/fwdbwd）+ mars/tests 一键 runner。
5. 性能基线（同栈 FA2/SDPA 对照 + 块稀疏收益，PERF.md）。
6. 文档与发布（README 十节、AGENTS.md、四态清单、审计、双仓推送）。

## 验证入口

```bash
source mars/tests/env.sh
bash mars/tests/run_all.sh
```
