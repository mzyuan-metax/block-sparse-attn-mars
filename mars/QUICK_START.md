# QUICK_START —— 详细编译 / 验证 / 运行

根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；本文件收录完整步骤、
环境细节与排错。环境快照见 `ENV.md`。

## 1. 编译（离线真卡机）

### 1.1 环境

```bash
export CUDA_HOME=$HOME/fa-cudir        # 编译器包装目录：bin/nvcc,gnu -> cucc -> htcc
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE
export FLASH_ATTN_LOCAL_VERSION=mars3.10.2.6   # 可选：wheel 本地版本后缀
```

要点：

- `CUDA_HOME` 必须指向 cu-bridge 本尊目录（`$HPCC_PATH/tools/cu-bridge` 或其包装
  `$HOME/fa-cudir`）；**不要把 cucc/nvcc 软链进中转目录**（cu-bridge 以自身目录定位
  conf.json）。
- `HPCC_PATH` 必须先于任何 `import torch`（torch 的 hpcc 集成以它为键：
  `torch._utils_internal.USE_HPCC`）。
- htcore 内核编译较重（12 组 kernel：fwd/bwd × hdim32/64/128 × fp16/bf16 ×
  causal/非 causal）；共享机建议 `taskset -c 0-7 nice -n 10` 限核降优先级，
  并预留充足超时（nohup + 轮询，勿用短超时 ssh 单连接）。

### 1.2 构建

```bash
cd Block-Sparse-Attention
python setup.py bdist_wheel -d dist
# 产物：dist/block_sparse_attn-0.0.2+mars3.10.2.6-cp312-cp312-linux_x86_64.whl
```

`setup.py` 在 `HPCC_PATH` 下跳过 CUDA >= 11.7 门槛（cu-bridge 兼容版本报告偏低）。

### 1.3 安装

```bash
pip install --no-index --find-links dist dist/block_sparse_attn-*.whl
```

## 2. 验证（真卡）

### 2.1 前置

```bash
# GPU 排队（共享机；flock 用法：flock file cmd，勿加 --）
flock -w 7200 /home/test/.gpu-test.lock <command>
# 测前查空闲
ht-smi | tail -12
```

### 2.2 一键功能测试

```bash
source mars/tests/env.sh                      # HPCC_PATH / LD_LIBRARY_PATH / GPU
bash mars/tests/run_all.sh                    # 全量（上游 432/288 复现 + mars 四套件）
bash mars/tests/run_all.sh --quick            # 跳过上游复现网格
CUDA_VISIBLE_DEVICES=1 bash mars/tests/run_all.sh   # 指定卡
```

runner 行为：自动 export 环境 → 锁存在时 flock 包裹（re-exec 保留参数）→ 依次运行
`upstream-fwd`（432 用例）、`upstream-fwdbwd`（288 用例）、`mars-test_*` 四套件 →
SUMMARY + 非零退出码。日志落 `mars/reports/logs/`。

### 2.3 判据

- 上游门控：`maxdiff(kernel, fp32-ref) <= 2× maxdiff(pytorch-ref, fp32-ref)`
  （前向；dq/dk/dv 为 3×）；pytorch 参考以 kernel dtype 运行（dtype 自洽）。
- mars/tests 数值对拍同样沿用上门口控；`test_known_boundary_ragged_blockmask`
  为 KI-BSA-01 的可执行复现（xfail，修复后应转 PASS/XPASS 可见）。

### 2.4 上游套件单独运行

```bash
export HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=1
python -m pytest block_sparse_tests/fwd/test_correctness/full_test.py -q
python -m pytest block_sparse_tests/fwd_bwd/test_correctness/full_test.py -q
```

完整网格为 14400 用例/套件；既有结论（432/288）对应 run_all.sh 内的 `-k` 子集网格
（nheads=16/batch=1/sparsity{0,0.3,1.0}/sink1-local3/seqlen{113×203,1024×1024}/mha+gqa）。

## 3. 运行（Demo）

```bash
# 最小块稀疏前向示例（自包含，无需 flash_attn）
CUDA_VISIBLE_DEVICES=1 python mars/samples/basic_blockmask/run_demo.py
```

上游性能脚本（需 flash_attn 作基线对照）：

```bash
python block_sparse_tests/fwd/test_performance/blocksparse.py
python block_sparse_tests/fwd/test_performance/token_streaming.py
python block_sparse_tests/fwd_bwd/test_performance/block_streaming.py
```

## 4. 排错

| 现象 | 处置 |
|---|---|
| `libhtomp.so: cannot open shared object file` | `LD_LIBRARY_PATH` 缺 `$HPCC_PATH/htgpu_llvm/lib`；source `mars/tests/env.sh` |
| `USE_HPCC` 为假 / 设备不可见 | `HPCC_PATH` 未在 import torch 前 export |
| 队列创建挂起（`htkwCreateQueueBlock ioctl ... timeout`） | 目标卡有外部负载；`ht-smi` 查空闲，排队等待，勿抢卡 |
| 编译超时 | nohup + setsid 后台化 + 轮询日志；`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3` |
| hdim32 反向梯度错误 | 检查 bwd tile 是否保持 `kBlockM=128`（=64 会使 gmem-copy atom 退化，见 PORT-DIFF 第 9 项） |
