# PORT-DIFF —— 相对上游差异清单

上游：mit-han-lab/Block-Sparse-Attention 0.0.2（FlashAttention-2.4.2 衍生）。
本移植为**深度移植**：改写的是执行模型，不只是标识符。Mars htcore warp = 64 lane、
原生 16×16×16 MMA；上游面向 NVIDIA SM80（32-lane、16×8×16）。

## 执行模型适配清单（13 项）

| # | 适配项 | 上游（SM80） | 移植（htcore） | 验证方式 |
|---|---|---|---|---|
| 1 | MMA atoms | `SM80_16x8x16_F32F16F16F32_TN` / `..._BF16...` | `HPCC_16x16x16_F32F16F16F32` / `HPCC_16x16x16_F32BF16BF16F32`（SDK cute atoms，ThrID=64）；ALayout==BLayout==CLayout → QK^T 累加器片段直接作 P@V 的 A 操作数，m16n8 寄存器重排（`convert_layout_rowcol_Aregs`）消失 | 全部数值对拍（432+288+mars/tests） |
| 2 | 线程模型 | `kNThreads = kNWarps*32`；tidx/32、lane%8 等 | `kNThreads = kNWarps*64`；warp 相对索引全改（tidx/64、lane%16、lane/16、dropout 块 16x32→16x64/16x16-tile） | 全部数值对拍 |
| 3 | 行归约 | softmax max/sum 按 NVIDIA quad 模式 | 按共享行 lane 归约（{r,r+16,r+32,r+48}、`Partialreduce64`）；shuffle 掩码加宽 64 位 | 全部数值对拍（softmax 归一化错误即失败） |
| 4 | S_dmask 输出 | 手工匹配的 `GmemTiledCopyP` 枚举 | 经 MMA `partition_C` 写出（布局精确），与 legacy tPgP 指针同步推进——**blockmask skip 迭代也推进位置**，否则后续 tile 错位 | `test_dropout`（skip 对位 + 归一化契约） |
| 5 | Dropout | philox 按 NVIDIA 布局 | 按元素 16×16 tile + tile 内列位置逐元素施加（布局无关），fwd/bwd 复现相同模式（offset 无 per-thread 项） | `test_dropout`（比例 + 确定性 + 模式复现） |
| 6 | 反向 dQ 累加 | 手工枚举（m16n8/256 线程） | 经 `TiledMmadQ::partition_C` 读写；gmem copy 线程布局按 kNThreads 参数化 | `test_backward`（3× 门控） |
| 7 | Smem 拷贝 | LDSM（ldmatrix）atom；`warpcontiguousN`（硬编码 m16n8 ValLayout=2） | LDSM → `DefaultCopy`（SDK LDSM 仿真只服务 64-lane warp 的 lane<32）；warpcontiguousN → 普通 `make_tiled_copy_B/C` | 全部数值对拍 |
| 8 | cp.async | 异步拷贝 + fence/wait | `Has_cp_async=false`（SDK 同步仿真），fence/wait 退化 no-op | 构建 + 全部数值对拍（功能无影响） |
| 9 | 共享内存重切分 | NVIDIA 128×128 tile（~128KB smem） | 64KB smem/block 硬上限——按 head dim 重选 tile：hdim32 (128,64)、hdim64 (64,64)、hdim128 (32,64)；atom 布局 NS=1。**hdim32 反向必须 kBlockM=128**（=64 使 gmem-copy atom 退化单 M-pass、反向梯度出错） | `_get_block_size` 契约测试 + `test_backward` 全 head dim（hdim32 陷阱回归） |
| 10 | Python 契约 | `_get_block_size` 返回 NVIDIA tile；`convert_flash_attn_S_to_softmax` 做 m16n8k16 片段散射解码 | `_get_block_size()` 返回 htcore tile 尺寸；convert 跳过片段散射解码（S_dmask 已自然序） | `test_api_surface`（契约 + S_dmask 自然序经 dropout 对拍验证） |
| 11 | cutlass → hctlass | 自带 csrc/cutlass 子模块 | SDK CUTLASS 移植 hctlass；子模块不用 | 构建 + 全部数值对拍 |
| 12 | PTX 可移植化 | `cvt.rn.relu.f16x2.f32`、`mul.wide.u32`（philox）、`set.le.u32.f16x2` | 位精确可移植 C++（htcore 不支持这些指令） | dropout 位精确确定性测试 + 数值对拍 |
| 13 | setup.py | CUDA >= 11.7 门槛 | `HPCC_PATH` 下跳过门槛（cu-bridge 兼容版本报告偏低） | 构建成功 |

## 构建系统改动

- `setup.py`：HPCC_PATH 门槛跳过（第 13 项）；编译链经 cu-bridge（nvcc/gnu → cucc → htcc）。
- 内核实例化：fwd/bwd × hdim32/64/128 × fp16/bf16 × causal/非 causal（12 组 .cu，
  `generate_kernels.py` 生成）；tile 配置按第 9 项重切。

## 未改动面

- 上游 Python API 签名与语义（`block_sparse_attn_func` / `token_streaming_attn_func` /
  `block_streaming_attn_func`）保持；`bert_padding` 未动（含其上游缺陷，见 KNOWN-ISSUES）。
- 上游正确性套件（`block_sparse_tests/`）原样保留（裁剪后的 full_test 网格 + utils）。
