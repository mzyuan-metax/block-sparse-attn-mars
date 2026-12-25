# PORT-HISTORY —— 版本移植记录

## 移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-17/18 | mit-han-lab/Block-Sparse-Attention 0.0.2 | 3.10.2.6 | 执行模型重写 13 项（PORT-DIFF） | —（首版） | fwd 432 passed / fwdbwd 288 passed（上游门控） | main + 0.0.2，tag v0.0.2 |
| 2026-12-25 | 同上（复核 + 测试闭环） | 3.10.2.6 | 无源码改动；新增 mars/tests 功能测试闭环、四态清单、性能基线、文档体系 | 性能基线建立（PERF.md：块稀疏收益 1.2–4.2×；BSA-1.0 vs 同栈 FA2 差 4.4–8.8×，优化空间评估登记） | 复核：432+288 复跑通过；扩展抽样 4104 例通过（mqa/batch2/nheads32/多稀疏度/多 seqlen/exact-streaming）；mars/tests 83+1xfail；发现 KI-BSA-01（ragged blockmask 边界）/KI-BSA-02（3D einsum 平台）/KI-BSA-03/04 | main + 0.0.2（增量提交） |

## 转支持记录

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （本版本无转支持项；KI-BSA-01 为待深挖边界缺陷，非初判不支持项） | — | — | — | — | — | — |

## 反哺去向（§0.10）

| 日期 | 类别 | 目标技能 | 经验摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-block-sparse-attn` | 复核结论 + KI-BSA-01 边界（ragged blockmask 列越界）+ KI-BSA-02 规避 + streaming 语义参数契约（exact=token/非 exact=块、causal 逐 token 裁剪叠加）+ lse 自然对数约定 + S_dmask=exp(score−cummax) 符号位语义 + 测试闭环口径（项目技能稿：`skill-update-SKILL.md`） |
| 2026-12-25 | ② 平台技能 | `mars-hpcc-dev-frameworks`（hcPyTorch 兼容边界）/ `mars-hpcc-gpu-specs` | torch.einsum 3D 无批操作数在 hpcc 后端结果错误（matmul/bmm/4D 正确）——参考实现/框架代码避坑；与 flash-moba 批的 htcore 执行模型经验互证（行归约/MMA atom 重写口径一致） |
| 2026-12-25 | ③ 项目规范技能 | `mars-hpcc-github`（建议，仅记录） | 「上游套件 padding 模式宽度」应纳入移植测试覆盖审视：mode="random" 仅 20 token 浮动会掩盖 ragged 边界缺陷——建议总规范补充「varlen 类项目测试须覆盖大长度差异」检查点 |
