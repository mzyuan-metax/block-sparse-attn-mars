# UPSTREAM-TRACK —— 上游同步追踪

> 记录官方上游 main/tag 的新版本追踪（§6A.17）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-17 | mit-han-lab/Block-Sparse-Attention @ 49d6c39（0.0.2 基线，真机开发树勘察 commit） | 初次移植基线：0.0.2 全量源码（fwd/bwd kernel + 上游裁剪测试套件） | —（基线导入） | main + 0.0.2 |
| 2026-12-25 | 同上（无新版本） | 无上游同步动作；功能测试闭环 + 文档体系增量 | 复核 432+288 通过；扩展抽样 4104 通过 | main + 0.0.2 |

## 上游动态备注

- 上游 News（README.orig.md）：2025/12 更新——支持 Hopper/Blackwell、对齐
  FlashAttention 2.8.3 编译优化。本移植基线为 0.0.2（FA 2.4.2 衍生）；上游后续
  版本（对齐 FA 2.8.3 的更新）未同步——同步需重放 13 项执行模型适配（PORT-DIFF），
  属独立移植决策（tag 分支不自动移植，§1A）。
- 上游 TODO（README.orig.md）：blockmask 存储优化（降峰值显存）——与本项目
  PERF.md 优化台账互参。
