# ENV —— 离线真机环境快照

> 环境事实记录（§6A.14）；约束与踩坑见根目录 `AGENTS.md`。不含内网 IP/凭据。

## 硬件

- Mars GPU × 2（64 GB HBM/卡；测试钉单卡，`CUDA_VISIBLE_DEVICES` 选卡）
- 共享机：GPU 测试走 `flock -w 7200 /home/test/.gpu-test.lock` 排队；测前 `ht-smi | tail -12`
  查空闲，测毕复核释放（Process 段 `no process found`）

## 软件栈

| 项 | 版本/路径 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（3.10.2.6） |
| 内核驱动 / ht-smi | 3.100.2 |
| 工具链 | `/opt/hpcc/htgpu_llvm`（htcc）+ `/opt/hpcc/tools/cu-bridge`（nvcc/gnu → cucc） |
| 编译器包装目录 | `$HOME/fa-cudir`（`bin/nvcc`、`bin/gnu` → cucc；**勿软链进中转目录**） |
| Python | 3.12.11（venv：`/home/test/fa-venv`） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6 |
| 运行依赖 | 见 `mars/requirements.txt`（einops 等） |

## 环境变量（完整集合）

```bash
export CUDA_HOME=$HOME/fa-cudir
export HPCC_PATH=/opt/hpcc
export PATH=$CUDA_HOME/bin:$HPCC_PATH/htgpu_llvm/bin:$PATH
export LD_LIBRARY_PATH=$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:$HPCC_PATH/ompi/lib:$LD_LIBRARY_PATH
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
export BLOCK_SPARSE_ATTN_FORCE_BUILD=TRUE
export FLASH_ATTN_LOCAL_VERSION=mars3.10.2.6   # 可选：wheel 本地版本后缀
```

要点：

- `HPCC_PATH` **先于 import torch**（`torch._utils_internal.USE_HPCC` 以它为键）。
- `LD_LIBRARY_PATH` 必含 `$HPCC_PATH/htgpu_llvm/lib`（`libhtomp.so` 运行解析；
  非交互 shell 不读 ~/.bashrc）。
- 编译限核：共享机 `taskset -c 0-7 nice -n 10`，`-j` 相应调低。

## wheel 存档

- `/home/test/block-sparse-attn-wheels/block_sparse_attn-0.0.2+mars3.10.2.6-cp312-cp312-linux_x86_64.whl`
  （54 MB；与 fa-venv 已安装扩展 md5 一致：`7baae1bcb1cec5d4cb91241316b38679`）

## 依赖安装来源

离线：`pip install --no-index --find-links <wheelhouse> ...`（见 `mars/scripts/install_deps.sh`）。
