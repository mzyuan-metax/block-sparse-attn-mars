# samples/ —— Demo 案例

一案例一文件夹：可运行入口 + 结果 + 案例 README。

| 案例 | 说明 | 运行 |
|---|---|---|
| `basic_blockmask/` | 最小块稀疏前向：blockmask 控制 + 与朴素参考对拍 | `CUDA_VISIBLE_DEVICES=1 python mars/samples/basic_blockmask/run_demo.py` |

上游性能脚本（需 flash_attn 基线对照，非本目录案例）：
`block_sparse_tests/{fwd,fwd_bwd}/test_performance/`。
