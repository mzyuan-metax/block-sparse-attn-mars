# mars/tests — 功能测试套件（一键运行）

block-sparse-attn-mars 的可复现功能测试。**入口：`run_all.sh`**（自动 export
HPCC_PATH / LD_LIBRARY_PATH，真机共享卡时自动取 GPU 锁）。

## 运行条件

- Mars GPU 真卡（`CUDA_VISIBLE_DEVICES` 选卡，默认 0）；
- 已安装 `block_sparse_attn` wheel 的 Python 环境（含 pytest、einops）；
- `HPCC_PATH` 指向 SDK（默认 `/opt/hpcc`；**必须先于 import torch**——torch 的
  hpcc 集成以它为键）。`run_all.sh` / `env.sh` 自动处理。

## 手动运行

```bash
source mars/tests/env.sh          # 环境（HPCC_PATH 等）
python -m pytest mars/tests/ -q   # 全部 mars 套件
bash mars/tests/run_all.sh        # 一键（含上游套件复现）
bash mars/tests/run_all.sh --quick  # 跳过上游 432/288 复现网格
```

## 套件清单

| 文件 | 覆盖 | 判据 |
|---|---|---|
| `test_api_surface.py` | 函数 API：`block_sparse_attn_func` / `token_streaming_attn_func` / `block_streaming_attn_func`；`_get_block_size` htcore tile 契约；`convert_blockmask` 编码；`bert_padding` 往返；lse 约定 | 上游 2× 门控 vs fp32 朴素参考 |
| `test_numerics.py` | 算子前向：blockmask 图案（对角/随机密度/全 skip）、causal、mha/gqa、fp16/bf16、head dim 32/64/128、varlen 批独立性、SDPA 对照、稀疏生效性 | 上游 2× 门控 |
| `test_backward.py` | 算子反向：dq/dk/dv vs fp32 autograd 参考（hdim32=kBlockM128 陷阱回归）、dropout 模式复现（S_dmask 解码 keep-mask 喂参考）、确定性、streaming 反向 | 上游 3× 门控 |
| `test_dropout.py` | dropout 路径：比例统计、S_dmask 符号位编码、softmax 归一化契约（\|P\| 行和≈1）、skip 迭代对位、确定性、p=0 直通 | 统计容差 + 位精确 |
| `run_all.sh` | 一键 runner：上游 432/288 复现 + 上述四套件 + SUMMARY | rc 汇总 |

## 结果判读

- 每个套件 pytest 汇总行（`N passed`）即结果；`run_all.sh` 末行 `ALL SUITES PASSED`
  为全绿，否则逐项 rc 与 `mars/reports/logs/` 日志可查。
- 上游套件复现（`upstream-*`）使用与既有结论一致的 `-k` 子集网格
  （nheads=16/batch=1/sparsity{0,0.3,1.0}/sink1-local3/seqlen{113×203,1024×1024}/
  mha+gqa）：fwd 432 例、fwdbwd 288 例。
- 数值门控沿用上游：`maxdiff(kernel, fp32-ref) ≤ 2× maxdiff(pytorch-ref, fp32-ref)`
  （前向；dq/dk/dv 为 3×），pytorch 参考以 kernel dtype 运行（dtype 自洽）。

## 与执行模型适配点的对应

13 项 htcore 适配（见 `mars/docs/PORT-DIFF.md`）的验证映射：MMA atoms/线程模型/
行归约/smem 拷贝 → 全部数值对拍；S_dmask 写出与 skip 推进 → `test_dropout`
（skip 对位 + 归一化）；dropout philox → `test_dropout`（比例 + 确定性 +
fwd/bwd 模式复现）；反向 dQ 累加与 hdim32 kBlockM=128 → `test_backward`；
`_get_block_size`/S 解码 Python 契约 → `test_api_surface`。cp.async 退化、
cutlass→hctlass、setup.py 门槛为构建期项，由 wheel 构建与全量通过覆盖。
