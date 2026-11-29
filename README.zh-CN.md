<p align="center">
  <img src="docs/assets/banner.zh-CN.png" alt="Habitus：让编程 agent 记住你，也懂你的作息" width="820">
</p>

<p align="center">
  <a href="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml"><img src="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/kkxx939-bot/Habitus?color=111111" alt="许可证"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-111111" alt="Python 3.12 | 3.13 | 3.14">
  <img src="https://img.shields.io/badge/node-%E2%89%A518-111111" alt="Node ≥ 18">
</p>

<p align="center">
  <a href="docs/architecture.zh-CN.md"><b>架构</b></a> ·
  <a href="docs/plugins-and-cli.zh-CN.md"><b>插件与命令行</b></a> ·
  <a href="docs/http-api.zh-CN.md"><b>HTTP API</b></a> ·
  <a href="README.md"><b>English</b></a>
</p>

---

编程 agent 每开一个新会话就把你忘了，也从来不会留意你平时都在做什么。

**Habitus** 是一个本机服务，加上装进编程 agent 的插件。它把你和 agent 的对话记成长期记忆，你开口时交还给 agent。打开作息这一半后，它还会学出你自己的规律：平时该做的事到了时间还没做，agent 会先问你一句。

支持 Codex、Claude Code、OpenCode、pi、ZCode 和 DeepSeek Harness。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works.zh-CN-dark.png">
    <img src="docs/assets/how-it-works.zh-CN.png" alt="工作流程：插件每轮把对话送到本机服务；记忆写成 Markdown 卡片，你开口时交给 agent；作息每天找规律，每 15 分钟检查该做的事做了没有，没做就让 agent 先问你" width="900">
  </picture>
</p>

## 特点

- **记忆就是 Markdown 文件。** 都在 `~/.habitus/habitus/` 下，分档案、偏好、实体、工具四类，打开就能看。
- **只要一个对话模型。** 不用向量库，模型读目录概览、读整张卡片来找记忆。
- **记的东西有出处。** 工具的用法只从真实发生过、有结果的工具调用里写。
- **不乱提醒。** 新学到的规律先只在后台记账，准确率够了才开口；后来不准了，会自己退回去不说话。
- **不挡你的路。** 服务没起来时你的话照常发出去；对话先排队，稍后重送，不会重复。
- **数据留在本机。** 服务只监听本机地址，图片等媒体先去掉；唯一的外发请求是给你自己配置的对话模型。

## 支持的宿主

| 宿主 | `--harness` | 状态 |
|---|---|---|
| OpenAI Codex | `codex` | ✅ 真机测过记忆和提醒¹ |
| Claude Code | `claude-code` | ✅ 真机测过记忆¹ |
| pi | `pi` | ✅ 用真实的 pi 1.3.0 扩展加载器验证过 |
| OpenCode | `opencode` | 🧪 已接入，还没在真实的 OpenCode 里跑过 |
| ZCode | `zcode` | 🧪 按 v3.15.1 源码接入，还没实测 |
| DeepSeek Harness | `dsh` | 🧪 按 0.2.1-rc.2 源码接入，还没实测 |

<sub>¹ 测试在 2026 年 11 月记忆部分改版之前，改版后待重测。各宿主的已知局限（hook 覆盖哪些事件、子代理、Node 版本）见[插件与命令行](docs/plugins-and-cli.zh-CN.md)。</sub>

## 快速开始

需要 Python ≥ 3.12、Node ≥ 18，以及一个对话模型的 API key。

```sh
# 1. 本机服务（还没上 PyPI，从仓库装）
pip install "habitus[server] @ git+https://github.com/kkxx939-bot/Habitus"

# 2. 命令行和宿主插件
npm install -g habitus

# 3. 配置：对话协议、地址、模型、API key、时区
habitus-server init

# 4. 起服务（前台运行，http://127.0.0.1:8787）
habitus-server serve

# 5. 另开一个终端：装插件并做一次体检
habitus plugin install --harness codex    # 可以重复 --harness；省略就装进本机找到的全部宿主
habitus doctor
```

> [!NOTE]
> **Codex 用户：** 装完后在 Codex 里输入一次 `/hooks`，批准 Habitus 的 hook。

到这一步记忆就开了，照常和 agent 聊就行。想看记了什么用 `habitus memory tree`，想查用 `habitus recall "<问题>"`。

### 打开作息提醒

提醒默认是关的。在 `~/.habitus/config.yaml` 里加上下面三段，重启服务即可：

```yaml
behavior:
  primary_subject: "我"   # 跟踪的是谁；填任何非空的名字就打开
scene:
  enabled: true           # 要先开 behavior
foresight:
  enabled: true           # 要先开 scene
```

全部配置项及注释见 [`habitus/config/example.yaml`](habitus/config/example.yaml)。

## 工作原理

**记忆。** 每一轮结束后，插件把这一轮的对话送到本机服务。后台任务读这段对话和它涉及的已有卡片，由模型提出改动，代码校验格式和来源之后才写进卡片。你开口时，服务先看目录概览，再读完整卡片，把用得上的交给 agent。

**作息。** 每一轮被记成一件事，比如"写周报"。每天 Habitus 算一遍哪些事稳定地出现在什么时候、跟在什么事后面。之后每 15 分钟看一次：照规律该做的事，时间到了做了没有。没做就提醒，你的回答和这件事后来有没有发生都记下来，决定这条规律以后还能不能开口。

完整的说明和一个贯穿例子（周四下午写周报）见[架构](docs/architecture.zh-CN.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [架构](docs/architecture.zh-CN.md) | 记忆、作息、规律、提醒各自怎么工作，附贯穿例子 |
| [插件与命令行](docs/plugins-and-cli.zh-CN.md) | 每个 hook 做什么、注入格式、断线重送、环境变量、完整命令参考 |
| [HTTP API](docs/http-api.zh-CN.md) | 接口、特性、错误码 |
| [`example.yaml`](habitus/config/example.yaml) | 全部配置项与默认值 |

## 现状

Habitus 处在**早期阶段（0.1）**。

- 本机服务还没上 PyPI；两个命令行工具的帮助和提示目前只有中文。
- 物理一侧（来自可穿戴设备的行为）已经设计好，还没有把数据送进来的接口。
- 节假日数据只带了中国大陆和新加坡的，其他地区可以自己提供数据文件（`locale.calendar_path`）。

## 参与开发

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt && uv pip install --python .venv -e . --no-deps
bash scripts/ci.sh        # 和 CI 同一条链：lint、格式、mypy、pyright、Python 与 Node 测试
```

CI 在 macOS、Linux、Windows 上分别用 Python 3.12、3.13、3.14 跑全部测试。插件在 [`plugins/`](plugins/) 下（即 npm 包，见[它的 README](plugins/README.md)）。改某个模块之前先读 [`AGENTS.md`](AGENTS.md) 和 [`docs/agents/`](docs/agents/) 里对应的那份；代码遵循的编号设计决定见[设计裁定](docs/rulings/README.md)。

## 致谢

记忆这一半有几处设计照 [OpenViking](https://github.com/volcengine/OpenViking) 的做法：L0/L1 目录概览，按 pending token 在一轮结束后封存对话，以及把没通过校验的提取候选发回模型修补一轮。只借了设计，没有复制代码（OpenViking 是 AGPL-3.0）。

## 许可证

[Apache-2.0](LICENSE)。DeepSeek Harness（MIT）、OpenCode（MIT）、pi（MIT）、ZCode（Apache-2.0）的插件只按它们公开的插件 / hook 接口和会话格式对接，不含它们的代码。
