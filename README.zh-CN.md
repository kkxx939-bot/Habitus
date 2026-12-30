<p align="center">
  <img src="docs/assets/banner.zh-CN.png" alt="Habitus：让编程 agent 发现你该做还没做的事" width="820">
</p>

<p align="center">
  <a href="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml"><img src="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/kkxx939-bot/Habitus?color=111111" alt="许可证"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-111111" alt="Python 3.12 | 3.13 | 3.14">
  <img src="https://img.shields.io/badge/node-%E2%89%A518%20(%E5%85%A8%E5%AE%BF%E4%B8%BB%E5%BB%BA%E8%AE%AE%2022.15%2B)-111111" alt="Node >= 18（全宿主建议 22.15+）">
</p>

<p align="center">
  <a href="docs/architecture.zh-CN.md"><b>架构</b></a> ·
  <a href="docs/prediction-algorithm.zh-CN.md"><b>预测算法</b></a> ·
  <a href="docs/plugins-and-cli.zh-CN.md"><b>插件与命令行</b></a> ·
  <a href="docs/http-api.zh-CN.md"><b>HTTP API</b></a> ·
  <a href="README.md"><b>English</b></a>
</p>

---

**Habitus** 是一个面向编程 agent 的本地优先长期记忆与行为预测系统。它同时学习**你习惯怎么做事**（按工作区隔离的 Markdown 长期记忆）和**你通常在什么情况下会做哪些常做的事**（本机统计行为规律），当某件常做的事看起来该做却还没出现、且值得打扰你时，让 agent 在办完当前任务后轻问你一句。

支持 **Codex**、**Claude Code**、**OpenCode**、**pi**、**ZCode** 和 **DeepSeek Harness**。不需要向量数据库或 embedding 模型，全系统只用一个对话模型。

## 一个具体场景

*以下为示意流程，实际提示词与交互形态因宿主而异。*

假设你经常在周四下午让编程 agent 写周报，习惯存放在 `docs/weekly/`，按固定结构组织本周进展、问题与下周计划。用上一段时间后，Habitus 会从你的日常对话里分别学到两件事：

- **你习惯怎么写（长期记忆）：** 周报目录、结构模板与写作偏好沉淀成可直接阅读的 Markdown 卡片。
- **你通常什么时候会做（行为预测）：** 历史行为记录、星期、当地日历日型、距上次间隔与日内时间分布在本机训练成个人统计模型。

之后的某个周四，你正在让 agent 处理别的工程任务，而今天的记录里还没有出现写周报。如果提醒门禁判定值得开口，agent 会**先完成你当前正在交代的主任务**，再轻问你一句：

> **该写周报了**
>
> `现在就做` · `这次不用` · `知道了` · `已经做过了`

选「现在就做」，agent 可以按需通过 Habitus 内置的工作区召回 MCP 工具拉取项目上下文继续办理；选「这次不用」，Habitus 会抬高该行为的后续门槛，并默认暂停提醒 7 天。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works.zh-CN-dark.png">
    <img src="docs/assets/how-it-works.zh-CN.png" alt="工作流程：插件每轮把对话送到本机 Habitus 服务；预测侧把每一轮记成你做的一件事，每天更新规律模型与提醒门禁，每轮记完后按此刻检查是否有事到线，值得提醒时让 agent 在办完当前任务后轻问你一句；记忆侧写成 Markdown 卡片，你开口时按当前工作区交给 agent" width="900">
  </picture>
</p>

## 核心特点

- **从记住过去，走向发现可能遗漏的常做事。** 除了长期记忆，Habitus 还从真实交互里学习个人行为规律，只针对你反复出现的习惯在可能遗漏时开口，不泛泛猜测你下一步想干什么。
- **知道什么时候该闭嘴。** 「预测可能发生」与「此刻值不值得打扰你」分成独立的两步。即使预测分数很高，如果历史自然次数不够、你正在做这件事、今天已问过或处在拒绝冷却期，系统依然保持安静。
- **先办正事再轻问，且经转写实证闭环。** 插件指令 agent 先完整办完你的本轮主任务，再通过宿主提问工具（`pi` 上使用插件自带工具）给出固定四选一。只有会话转写实证 agent 确实问出了这道题，才会记成“说过”，而不仅是领取就算数。
- **区分自然行为与被提醒后的行为。** 归因于提醒后才完成的事情（未被及时的明确拒绝或「已经做过了」反馈覆盖时）会单独标记，不计入自然发生次数与自然日内时间分布（是否继续参与权重训练可通过 `scene.weights.learn_reminded` 配置）。
- **按工作区隔离的 Markdown 记忆与内置 MCP。** 档案、偏好、实体和经实证的工具用法全在 `~/.habitus/habitus/` 下明文存放。6 个宿主自动召回默认开启严格工作区隔离，同时提供 `habitus mcp`（`habitus_recall_workspace`）。
- **本机服务，边界清晰。** HTTP 服务只绑定回环地址，插件会剥离可识别的图片/媒体载荷；服务停机时你的对话照常发出，不拦宿主。

## 预测怎么工作

1. **记。** 每一轮你说过话的对话会被概括并归入一个行为词（例如“写周报”）；没有你发言的后台通知会记为“不是一件事”，不进入预测。
2. **学（每天一次，不调模型）。** 每天用截至昨天的历史从头重训每个词的本机统计权重表，并顺推更新提醒门禁表、习惯卡片与关系卡片。机器休眠、关机或服务未运行超过配置容忍时长（默认 30 分钟）的时段记为“未观测”空白，算“不知道”，不算“没做”。
3. **查（每轮记完后实时评估）。** 会话 lane 每记下一轮对话，就按此刻真实本地时钟对照最新权重表和昨日提醒表，检查各词当前开放段是否到线。
4. **问（办完当前任务后）。** 通过门禁的机会写入提醒出口，在你下一次发言时可由宿主领取（若行为分析仍在追赶则顺延）。agent 完成本轮主任务后，再询问尚未完成的提醒。
5. **结算与反馈。** 从会话转写实证哪些提醒真的问出以及你的作答，夜间结算据此调整逐词软门槛与显式拒绝冷却。

Habitus 只面向受日程约束或已经成形的规律行为，临时起意的一次性任务不在预测范围内。完整机制与贯穿示例见[架构](docs/architecture.zh-CN.md)。

## 什么时候会提醒我？

预测分数高不等于立刻弹窗。在默认门禁配置（`habitus.scene.gate/v2`）下，一项行为必须同时满足：

- **足够的自然历史：** 今天之前至少自然发生过 **5 次**（`min_occurrences: 5`）。
- **动态生效门槛：** 从校准基准分数线起步（默认 `target: 0.20` 对应 `0.70`，封顶 `0.95`），叠加逐词软偏移——误报一次抬高 `+0.08`，事前猜对平滑回落 `-0.08`。
- **正在做不催促：** 最近 **15 分钟** 内正在做或刚做过同类事时不提醒（`doing_now_minutes: 15`）。
- **每日上限：** 同一种行为默认每天最多提醒 **1 次**（`daily_limit: 1`）。
- **拒绝冷却：** 选「这次不用」会抬高门槛并暂停该项提醒 **7 天**（`reject_cooldown_days: 7`）；选「已经做过了」不计误报惩罚，并屏蔽该段训练。

提醒只在你与 agent 交互的过程中触发，你离开电脑时不会像闹钟一样在后台定时弹窗。

## 快速开始

需要 **Python ≥ 3.12**、**Node.js ≥ 18**（覆盖全部六个宿主建议 **Node 22.15+**：ZCode 需要 ≥ 22.13 才能免实验参数使用 `node:sqlite`，DeepSeek Harness 压缩日志需要 ≥ 22.15），以及任意兼容 OpenAI Chat Completions 或 Anthropic Messages 协议的对话模型（云端 API key 或本机免密模型均可）。

```sh
# 1. 本机 Python 服务（还没上 PyPI，从仓库安装）
pip install "habitus[server] @ git+https://github.com/kkxx939-bot/Habitus"

# 2. 命令行与宿主插件（npm）
npm install -g habitus

# 3. 初始化配置：对话协议、地址、模型、可选 API key 与时区
habitus-server init --no-start
```

<details>
<summary>想从同一份仓库源码直接本地打包安装 CLI？</summary>

```sh
git clone https://github.com/kkxx939-bot/Habitus.git
cd Habitus
python -m pip install ".[server]"
(cd plugins && npm pack)
npm install -g ./plugins/habitus-*.tgz
```

</details>

**打开预测（可选，默认关闭）。** 在 `~/.habitus/config.yaml` 中加入下面三段：

```yaml
behavior:
  primary_subject: "我"   # 填入任意非空标识即启用行为记录
scene:
  enabled: true           # 需先启用 behavior
foresight:
  enabled: true           # 需先启用 scene
```

启动服务并安装插件（按下面分步执行时，在 `init` 向导中可跳过自动装插件）：

```sh
# 4. 前台启动本机服务（默认 http://127.0.0.1:8787）
habitus-server serve

# 5. 另开一个终端：安装插件并做体检
habitus plugin install --harness codex   # 可重复 --harness；省略则安装到本机检测到的全部宿主
habitus doctor
```

> [!NOTE]
> **Codex 用户：** 安装后在 Codex 中输入一次 `/hooks` 批准 Habitus 的 hook。提醒功能还需要当前 Codex 模式支持提问工具（CLI 为 `request_user_input`，Desktop 为 `request_user_input_async`；`habitus doctor` 会检查 CLI 侧特性并在未开启时提示）。

长期记忆在对话段封存后自动沉淀（一轮结束后按容量门槛检查封存，主动 flush 或超时闲置也会触发封存，其中闲置的未完成轮次会先补齐中断记录）。用 `habitus memory tree` 浏览记忆卡片，用 `habitus recall "<问题>"` 做跨工作区检索，或通过 `habitus mcp` 接入 MCP 客户端。配置示例与参数说明见 [`habitus/config/example.yaml`](habitus/config/example.yaml)。

## 支持的宿主

| 宿主 | `--harness` | 接入方式 | 当前验证状态 |
|---|---|---|---|
| OpenAI Codex | `codex` | Hooks + MCP | ⚠️ 改版前真机测过提醒与记忆；改版后待复测 |
| Claude Code | `claude-code` | Hooks + MCP | ⚠️ 改版前真机测过记忆；改版后待复测 |
| pi | `pi` | 进程内扩展（自带 `ask_user` 与召回工具） | ⚠️ 改版前用 pi 1.3.0 加载器验证过；待复测 |
| OpenCode | `opencode` | 进程内插件 | 🧪 已接入，尚未真机实测 |
| ZCode | `zcode` | 与 Claude Code 共用插件包（需 Node ≥ 22.13） | 🧪 按 v3.15.1 源码接入，尚未实测 |
| DeepSeek Harness | `dsh` | Hooks + 会话日志（压缩日志需 Node ≥ 22.15） | 🧪 按 0.2.1-rc.2 源码接入，尚未实测 |

子代理会话与非交互会话（`claude -p`、Agent SDK、`codex exec`）会自动跳过，不召回、不提醒也不入库。各宿主 hook 细节、限制与 MCP 用法见[插件与命令行](docs/plugins-and-cli.zh-CN.md)。

## 记忆与行为记录

人能直接阅读的内容全部以 Markdown 存放在 `~/.habitus/habitus/` 下：

```text
~/.habitus/habitus/
├── profile.md            # 个人档案：角色、背景、稳定能力
├── preferences/          # 风格、工作流与项目/全局偏好
├── entities/             # 常打交道的项目、人、系统实体
├── tools/                # 来自真实成功工具调用的稳定用法
├── occurrences/session/  # 按天追加的行为发生记录
├── gaps/session/         # 未观测或未能理解的空白时段
├── habits/session/       # 可读的习惯卡片（频次与常见间隔）
└── relations/session/    # 可读的关系卡片（哪些因素让该行为更可能/更不可能）
```

记忆写入按封存的对话段顺序执行：模型提出卡片候选，代码校验 Schema 与真实工具调用来源（不合格退回修补一轮），通过后原子落盘。`habitus memory tree` 用于浏览前四类长期记忆卡片目录；`habits/` 与 `relations/` 是每日生成的只读派生记录，方便你直接打开查看模型到底学到了什么。

## 技术实现

Habitus 把三层职责拆得很清楚：**对话模型负责理解每一轮做了什么，本机统计模型负责学习个人行为规律，确定性规则负责决定何时开口。**

每天换代时，`habitus.scene.weights/v3` 在本机重训逐词正则化逻辑回归（活跃日指数衰减 + 循环坐标下降）并结合 6 桶经验贝叶斯尾生存曲线（区分当天首次与重复发生），综合今天已做的其他事、近期历史、间隔天数、星期、当地日历日型与日内时段。`habitus.scene.gate/v2` 在评分之外独立维护逐词生效门槛与显式拒绝冷却。完整数学公式、因果切段规则与反馈归因详见[预测与提醒算法详解](docs/prediction-algorithm.zh-CN.md)。

## 数据与隐私

- **本机优先：** `habitus-server` 仅监听本机回环地址；记忆卡片、行为记录与统计模型训练均在本机运行。
- **模型边界：** 对话理解、记忆抽取与召回判断会把相关文本发给你配置的对话模型。若使用云端 API，对应文本会发送到该模型服务商；你也可以接入兼容 OpenAI / Anthropic 协议的本机模型，无需 API key。
- **媒体与可观测性：** 插件会把可识别的媒体载荷（图片、base64、`data:` URL）替换为大小与哈希占位，但不会自动清除纯文本中的敏感信息。可选的 OTLP 追踪可在 `observability.tracing` 中配置。

## 现状与限制

Habitus 处在**早期阶段（`0.1`）**：

- **预测与提醒：** v3 权重模型、v2 极简门禁、提醒出口与转写实证反馈闭环已完整实现并通过自动化测试（含 72 晚全量因果回放接缝测试），但目前**默认关闭、仍处实验阶段**，跨用户真实评测数据与改版后各宿主真机复测尚未补齐。
- **发行与语言：** Python 本地服务尚未发布到 PyPI；命令行输出目前以中文为主并夹带部分英文，本地服务发出的默认提醒题文与四个选项目前为中文（`该<词>了` 及四个中文选项）。
- **物理行为侧：** 运行时内部已有 `deliver_physical` 入口，但尚未提供面向可穿戴设备的公开 HTTP 接口。
- **节假日日历：** 内置中国大陆与新加坡 2025–2026 年数据；其他地区或年份可通过 `locale.calendar_path` 提供自定义目录。

## 文档

| 文档 | 内容 |
|---|---|
| [架构](docs/architecture.zh-CN.md) | 记忆、行为、v3 权重表、v2 提醒门禁与出口闭环的完整设计 |
| [预测与提醒算法详解](docs/prediction-algorithm.zh-CN.md) | Pure-L2 CCD、6 桶经验贝叶斯尾生存、严格因果切段、v2 门禁与防自激归因的完整推导 |
| [插件与命令行](docs/plugins-and-cli.zh-CN.md) | 各宿主 hook、注入格式、outbox 重送、MCP、环境变量与命令参考 |
| [HTTP API](docs/http-api.zh-CN.md) | 本机接口、协商特性与错误码 |
| [`example.yaml`](habitus/config/example.yaml) | 配置示例与参数说明 |

## 参与开发

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt && uv pip install --python .venv -e . --no-deps
bash scripts/ci.sh        # 和 CI 同一条链：lint、格式、mypy、pyright、Python 与 Node 测试
```

CI 在 macOS、Linux、Windows 上覆盖 Python 3.12、3.13、3.14 完整测试矩阵，在三平台跑 Node 22 插件测试，并并行跑独立的 72 晚预测 + 门禁接缝验证。插件位于 [`plugins/`](plugins/)（见[它的 README](plugins/README.md)）。改某个模块前请先读 [`AGENTS.md`](AGENTS.md) 和 [`docs/agents/`](docs/agents/) 中对应的文档。

## 许可证

[Apache-2.0](LICENSE)。DeepSeek Harness（MIT）、OpenCode（MIT）、pi（MIT）、ZCode（Apache-2.0）的插件只按它们公开的插件 / hook 接口和会话格式对接，不含它们的代码。
