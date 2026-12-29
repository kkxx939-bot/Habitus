# Habitus Repository Constraints

本文件约束仓库内所有人工和 Agent 变更。当前用户决策优先于历史实现，不得通过兼容层恢复已经删除的架构。

全部 Python 源码在唯一顶层包 `habitus/` 下，import 一律写 `habitus.<子包>`。各模块的设计不变量以本文件及 `docs/agents/` 下的对应文档为准。

## 总原则

- 先在源头保证正常链路；兜底只留一层：拦住、报出、不卡死。不为罕见情形加多级兜底，不拿旧数据顶替。
- 同一条上游记录对全部消费者是同一个事实；重叠或矛盾在一处确定性消解，再分发。
- 语义判断交给模型，代码只做 Schema、类型、身份等结构校验，不用关键词、正则、映射表近似；模型做不好的全局结构约束由输出形状或确定性代码保证，不靠提示词或重试。
- 新包先在 `tests/architecture/test_dependency_boundaries.py` 登记允许和禁止的 import。
- 会显示给最终用户的句子用大白话、不出内部术语；只进日志或 trace 的不限。
- 延后的改造在代码里只留一行 `TODO: 一句话说缺什么`，不把冗长讨论过程写进源码注释。

## 改哪里先读哪份

各模块的约束在 `docs/agents/` 下，改到对应路径之前先读那一份：

| 改这些 | 先读 |
|---|---|
| `habitus/behavior`、`scene`、`foresight`、`series`、`temporal`、`conditions`；`habitus/runtime/` 里的 generation、scene、foresight、model_queue、习惯卡片、关系卡片、各支的归约循环（`behavior_loop.py`）、量空当（`session_lane.py`）、白天判（`daytime_*`）、没落树判断的读法（`unsealed.py`）、按日子清文件（`dated_files.py`） | `docs/agents/behavior-scene-foresight.md` |
| `habitus/runtime/` 其余部分（Worker、租约、锁顺序、启停） | `docs/agents/runtime.md` |
| `habitus/config/`，或给任何领域加可调参数 | `docs/agents/config.md` |
| `habitus/model_client/`，或任何调用模型、处理结构化输出的代码 | `docs/agents/model-client.md` |
| `habitus/memory/conversation/`、`habitus/pre/conversation/` | `docs/agents/conversation.md` |
| `habitus/infrastructure/tree/`、`habitus/memory/{tree,document,schema}/`、`habitus/memory/uri.py` | `docs/agents/memory-tree.md` |
| `habitus/memory/editor/`、`habitus/infrastructure/editor/`、`habitus/memory/snapshot.py`、`field_ops.py` | `docs/agents/memory-editor.md` |
| `habitus/memory/{semantic,retrieval,recall}/`、`habitus/memory/browse.py` | `docs/agents/memory-retrieval.md` |
| `habitus/memory/workflow/`、`habitus/runtime/lifecycle_memory.py`、`lifecycle_retry.py` | `docs/agents/memory-jobs.md` |
| `habitus/integrations/`、`plugins/` | `docs/agents/integrations.md` |
| 各处的提示词文件（`prompt.py`、`prompts.py`） | `docs/agents/prompts.md` |

## 架构边界

全部 Python 源码与对外接口均以当前主链设计为准，不保留历史兼容层、迁移读取、禁用分支或新旧双轨。Python 发行名统一为 `habitus`。

## 工作区安全

- 修改前记录分支、HEAD、工作区状态、未跟踪文件和相关公开入口。
- 用户已有修改不得回退、覆盖或顺手格式化。
- 不做 git 写操作（commit、add、push、checkout、stash push 等），改动留在工作区由用户提交；README 仅在用户明确授权时修改。
- 代码注释和 docstring 只写这段代码做什么、不明显的为什么（一两句）；讨论过程、方案取舍和内部阶段代号不写进代码。
- 源码中的说明性注释和 docstring 统一使用中文；许可证声明、协议名称、公开标识符以及 `noqa`、`type: ignore` 等机器指令保持原样。
- 调整契约时检查所有调用者、运行时装配、Schema、Worker、SDK、HTTP、MCP、CLI 和外部集成。

## 验证

- 完整的 `scripts/ci.sh`（compileall、Ruff、MyPy、Pyright、pytest 含分支覆盖率、插件 `node --test`）串行要 30–43 分钟。一件事只在全部改完、审核的修补也落地之后统一跑一次；中途和小改动只跑相关检查：改过文件的 compileall、ruff check、ruff format --check、mypy、pyright，加相关单测、`tests/architecture/` 和受影响的集成测试。汇报里写明跑了哪些。
- 远端 `.github/workflows/ci.yml` 另做 wheel 内容检查与装包冒烟。涉及真实运行时或存储的改动，另做相应的 smoke check。
- 工具缺失或外部服务不可用时记录真实错误，不得伪造通过，也不得为运行检查随意修改依赖。
