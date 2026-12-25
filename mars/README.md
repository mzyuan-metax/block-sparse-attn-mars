# mars/ 目录说明

本目录存放 block-sparse-attn-mars 移植项目的全部项目文件（源码树保持上游原始结构，
移植新增文件统一在本目录）。

## 子目录与文件

| 路径 | 用途 |
|---|---|
| `README.md` | 本文件：目录总说明 |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根目录 README 只留代码块） |
| `ENV.md` | 离线真机环境快照（SDK/驱动/工具链/环境变量/wheelhouse） |
| `PERF.md` | 性能基准与优化台账（SDK 同口径基线 + 块稀疏收益 + 优化空间评估） |
| `PROMPT.md` | 完整移植/验证提示词（结构化文档） |
| `requirements.txt` | Python 运行依赖（精确版本，单一事实源） |
| `README.orig.md` | 上游 README 备份 |
| `docs/` | 项目文档：PORT-HISTORY / KNOWN-ISSUES / PORT-DIFF / UPSTREAM-TRACK / 文档索引 |
| `reports/` | 测试覆盖清单（算子 / 函数 API，四态）与运行日志 |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `samples/` | Demo 案例（一案例一文件夹） |
| `tests/` | 功能测试代码（一键运行：`tests/run_all.sh`） |
| `scripts/` | 依赖安装等脚本（`install_deps.sh`，离线感知） |

## 与根目录文档的分工

- **根目录 `README.md` / `README_CN.md`**：仓库门面（十节结构），编译/验证/运行只留
  可复制代码块；覆盖率结论见「功能」节。
- **`AGENTS.md`（根目录）**：约束、条件、过程描述、验证状态明细、审计记录、
  mars 版本标识（仓内唯一载体）。
- **本目录**：可复现资产（测试代码、基准数据、文档清单）与详细操作指南。

## 维护技能

本目录的结构与维护遵循以下技能（技能不随仓库推送，仅列名称）：

- `mars-hpcc-github` —— 目录规范、测试报告四态、README/AGENTS 规范、发布红线
- `mars-hpcc-offline-build` —— 离线真机编译运行方法论
- `mars-hpcc-block-sparse-attn` —— 本项目专属约定（执行模型适配清单、验证口径）
- `mars-hpcc-audit` —— 推送前审计门禁
