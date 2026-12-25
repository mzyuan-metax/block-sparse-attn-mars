# basic_blockmask —— 最小块稀疏前向示例

## 运行

```bash
source mars/tests/env.sh          # 或 export HPCC_PATH=/opt/hpcc
CUDA_VISIBLE_DEVICES=1 python mars/samples/basic_blockmask/run_demo.py
```

## 内容

- 512 token、4 头、head_dim 64、fp16；
- 显式 blockmask（128×128 块粒度：对角块 + 首列块被注意，其余跳过）；
- 与同 token 掩码的朴素 fp32 参考对拍，沿用上游客制
  `maxdiff(kernel, fp32-ref) <= 2× maxdiff(pytorch-fp16-ref, fp32-ref)`。

## 预期输出

```
output shape: (1, 512, 4, 64)  finite: True
max|kernel - fp32_ref| = <~1e-3>  (gate: <= 2x pytorch-fp16 deviation)
pytorch-fp16 deviation = <~1e-3>  -> gate PASS
DEMO OK
```

真机运行结果（2026-12-25，Mars GPU）：gate PASS（`DEMO OK`）。
