<p align="center">
  <img src="docs/assets/banner.png" alt="Habitus: memory and habits for coding agents" width="820">
</p>

<p align="center">
  <a href="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml"><img src="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/kkxx939-bot/Habitus?color=111111" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-111111" alt="Python 3.12 | 3.13 | 3.14">
  <img src="https://img.shields.io/badge/node-%E2%89%A518-111111" alt="Node ≥ 18">
</p>

<p align="center">
  <a href="docs/architecture.md"><b>Architecture</b></a> ·
  <a href="docs/plugins-and-cli.md"><b>Plugins & CLI</b></a> ·
  <a href="docs/http-api.md"><b>HTTP API</b></a> ·
  <a href="README.zh-CN.md"><b>中文</b></a>
</p>

---

Your coding agent forgets you between sessions, and never notices what you usually do.

**Habitus** is a local service with plugins for coding agents. It turns your conversations with the agent into long-term memory and hands it back when you speak. Turn on the habits side and it also learns your own routines: when something you usually do is due and hasn't happened, the agent asks you about it first.

Works with Codex, Claude Code, OpenCode, pi, ZCode and DeepSeek Harness.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.png">
    <img src="docs/assets/how-it-works.png" alt="How it works: after each turn the plugin sends the conversation to the local service; memory is written as Markdown cards and handed to the agent when you speak; habits are learned daily, checked every 15 minutes, and anything due but not done becomes a question from the agent" width="900">
  </picture>
</p>

## Highlights

- **Memory is plain Markdown.** It lives under `~/.habitus/habitus/` in four kinds (profile, preferences, entities, tools), and you can open any of it.
- **One chat model is all you need.** No vector database: the model browses directory overviews and reads whole cards.
- **Grounded facts.** Tool know-how is written only from tool calls that really happened and returned a result.
- **Reminders that earn the right to speak.** A new routine is tracked silently until its track record is good enough, and goes quiet again if it stops being right.
- **Never in your way.** If the service is down, your prompt goes through unchanged; conversations are queued and resent later, without duplicates.
- **Your data stays local.** The service listens on loopback only and strips media; the only outbound call is to the chat model you configured.

## Supported hosts

| Host | `--harness` | Status |
|---|---|---|
| OpenAI Codex | `codex` | ✅ Memory and reminders tested live¹ |
| Claude Code | `claude-code` | ✅ Memory tested live¹ |
| pi | `pi` | ✅ Checked against the real pi 1.3.0 extension loader |
| OpenCode | `opencode` | 🧪 Integrated, not yet run in a real OpenCode |
| ZCode | `zcode` | 🧪 Integrated from source (v3.15.1), not yet tested live |
| DeepSeek Harness | `dsh` | 🧪 Integrated from source (0.2.1-rc.2), not yet tested live |

<sub>¹ Tested before the November 2026 memory rework; a re-test is pending. For per-host limitations (hook coverage, subagents, Node versions), see [Plugins and command line](docs/plugins-and-cli.md).</sub>

## Quick start

You need Python ≥ 3.12, Node ≥ 18 and an API key for a chat model.

```sh
# 1. The local service (not on PyPI yet; install from the repository)
pip install "habitus[server] @ git+https://github.com/kkxx939-bot/Habitus"

# 2. The CLI and the host plugins
npm install -g habitus

# 3. Configure: chat protocol, base URL, model, API key, time zone
habitus-server init

# 4. Run the service (foreground, http://127.0.0.1:8787)
habitus-server serve

# 5. In another terminal: install the plugin and check everything
habitus plugin install --harness codex    # repeat --harness, or omit it to install into every host found
habitus doctor
```

> [!NOTE]
> **Codex users:** after installing, type `/hooks` in Codex once and approve the Habitus hooks.

That's it: memory is on. Talk to your agent as usual. See what Habitus has stored with `habitus memory tree`, and query it with `habitus recall "<question>"`.

### Turn on habit reminders

Reminders are off by default. To turn them on, add these three sections to `~/.habitus/config.yaml` and restart the service:

```yaml
behavior:
  primary_subject: "me"   # who is being tracked; any non-empty name turns it on
scene:
  enabled: true           # requires behavior
foresight:
  enabled: true           # requires scene
```

Every option is listed, with comments, in [`habitus/config/example.yaml`](habitus/config/example.yaml).

## How it works

**Memory.** After each turn the plugin sends that turn to the local service. A background job reads it together with the existing cards it touches; the model proposes changes, and code checks their format and source before any card is written. When you speak, the service reads the directory overviews, then the full cards, and hands the useful ones to the agent.

**Habits.** Each turn is recorded as one behavior, such as "write the weekly report". Once a day Habitus works out which behaviors reliably happen at certain times or after certain other behaviors. Every 15 minutes it checks whether something your routines say is due has happened yet. If not, it may remind you; your answer, and whether the behavior happened afterwards, are recorded and decide whether that routine may speak up again.

The full story, with a worked example (writing the weekly report on Thursday afternoons), is in [Architecture](docs/architecture.md).

## Documentation

| Doc | What is in it |
|---|---|
| [Architecture](docs/architecture.md) | How memory, habits, routines and reminders work, with a worked example |
| [Plugins and command line](docs/plugins-and-cli.md) | What each hook does, the injection format, resending, environment variables, the full command reference |
| [HTTP API](docs/http-api.md) | Endpoints, features, error codes |
| [`example.yaml`](habitus/config/example.yaml) | Every configuration option with its default (comments in Chinese) |

## Status

Habitus is **early-stage (0.1)**.

- The service is not on PyPI yet; the help and messages of both CLIs are in Chinese only.
- The physical side (behavior from wearables) is designed, but there is no endpoint yet for sending its data in.
- Holiday data ships only for mainland China and Singapore; for other regions you can supply your own file (`locale.calendar_path`).

## Contributing

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt && uv pip install --python .venv -e . --no-deps
bash scripts/ci.sh        # the same chain CI runs: lint, format, mypy, pyright, Python and Node tests
```

CI runs the full test suite on macOS, Linux and Windows with Python 3.12, 3.13 and 3.14. Plugins live in [`plugins/`](plugins/) (the npm package; see [its README](plugins/README.md)). Before changing a module, read [`AGENTS.md`](AGENTS.md) and the matching file in [`docs/agents/`](docs/agents/); the numbered design decisions the code follows are in [Design rulings](docs/rulings/README.md) (all in Chinese).

## Acknowledgements

Several designs on the memory side follow [OpenViking](https://github.com/volcengine/OpenViking): L0/L1 directory overviews, sealing a conversation after a turn based on pending tokens, and sending invalid extraction candidates back to the model for one repair round. Only the design is borrowed; no code was copied (OpenViking is AGPL-3.0).

## License

[Apache-2.0](LICENSE). The plugins for DeepSeek Harness (MIT), OpenCode (MIT), pi (MIT) and ZCode (Apache-2.0) are written only against their public plugin/hook interfaces and session formats; none of their code is included.
