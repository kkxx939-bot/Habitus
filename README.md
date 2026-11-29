<p align="center">
  <img src="docs/assets/banner.png" alt="Habitus: coding agents that notice what's due but not done" width="820">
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

You write the weekly report on Thursday afternoons. You run the full test suite before every release. You have never told your coding agent any of this, and it has never noticed.

**Habitus** learns your own routines from your turns with the agent. When something you usually do is due, hasn't happened, and Habitus is confident about it, the agent asks you first; you pick "Do it now" instead of explaining everything again. It also keeps long-term memory of who you are and how you work, and hands it back when you speak.

Works with Codex, Claude Code, OpenCode, pi, ZCode and DeepSeek Harness, and runs entirely on your machine.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.png">
    <img src="docs/assets/how-it-works.png" alt="How it works: after each turn the plugin sends the conversation to the local service; prediction records each turn as one thing you did, finds your routines daily, checks every 15 minutes whether something due has happened, and has the agent ask you if not; memory is written as Markdown cards and handed to the agent when you speak" width="900">
  </picture>
</p>

## Highlights

- **Notices what's due but not done.** It does not guess what you want next. It watches the things you do again and again, and speaks up only when one of them is missing at its usual time.
- **Silent until confident.** A new routine is tracked quietly at first. It may speak only once, counted conservatively, the behavior has followed the same situation at least 67% of the time; if it stops being right, it goes quiet again. Reminders per day are capped.
- **A light touch.** The agent asks with the host's own question tool and four fixed choices: Do it now / Not this time / Noted / Already done. No extra UI to install.
- **No credit for its own nudges.** Something you did *because* you were reminded does not count as the routine predicting it, so a routine cannot vote for itself.
- **Remembers who you are.** Profile, preferences, things you work with and tool know-how are plain Markdown files under `~/.habitus/habitus/` you can open. No vector database; one chat model is all you need.
- **Local-first.** The service listens on loopback only and strips media; the only outbound call is to the chat model you configured. If the service is down, your prompt goes through unchanged.

## How prediction works

1. **Record.** Each turn becomes one thing you did, such as "write the weekly report". Only turns where you said something count.
2. **Learn.** Once a day Habitus works out which behaviors reliably happen on a certain weekday or time of day, which reliably follow another behavior, and how often each one comes around. It compares only the time you were present: hours you were away count as "unknown", not "didn't do it".
3. **Watch.** Every 15 minutes it checks whether what your routines say is due has happened by the time its window closes.
4. **Ask.** If it hasn't, and that routine has earned enough trust, the agent asks you the next time you speak.
5. **Settle.** Your answer, and whether the behavior happened afterwards, go into an append-only ledger. That ledger decides whether the routine speaks up next time.

It only predicts regular behavior: things constrained by a schedule or that have become habits. Things you do on a whim are out of scope. The full mechanism, with a worked example (the Thursday weekly report), is in [Architecture](docs/architecture.md).

## Accuracy

The prediction layer is being rebuilt. Once that lands, this section will show results on real data: how often it is right when confident, how much better that is than guessing from your usual rates, how it compares with other proactive assistants, and what it still cannot do.

## Supported hosts

| Host | `--harness` | Status |
|---|---|---|
| OpenAI Codex | `codex` | ✅ Reminders and memory tested live¹ |
| Claude Code | `claude-code` | ✅ Memory tested live¹ |
| pi | `pi` | ✅ Checked against the real pi 1.3.0 extension loader |
| OpenCode | `opencode` | 🧪 Integrated, not yet run in a real OpenCode |
| ZCode | `zcode` | 🧪 Integrated from source (v3.15.1), not yet tested live |
| DeepSeek Harness | `dsh` | 🧪 Integrated from source (0.2.1-rc.2), not yet tested live |

<sub>¹ Tested before the November 2026 rework; a re-test is pending. For per-host limitations (hook coverage, subagents, Node versions), see [Plugins and command line](docs/plugins-and-cli.md).</sub>

## Quick start

You need Python ≥ 3.12, Node ≥ 18 and an API key for a chat model.

```sh
# 1. The local service (not on PyPI yet; install from the repository)
pip install "habitus[server] @ git+https://github.com/kkxx939-bot/Habitus"

# 2. The CLI and the host plugins
npm install -g habitus

# 3. Configure: chat protocol, base URL, model, API key, time zone
habitus-server init
```

**Turn on prediction.** Prediction is currently off by default. Add these three sections to `~/.habitus/config.yaml`:

```yaml
behavior:
  primary_subject: "me"   # who is being tracked; any non-empty name turns it on
scene:
  enabled: true           # requires behavior
foresight:
  enabled: true           # requires scene
```

Then start the service and install the plugin:

```sh
# 4. Run the service (foreground, http://127.0.0.1:8787)
habitus-server serve

# 5. In another terminal: install the plugin and check everything
habitus plugin install --harness codex    # repeat --harness, or omit it to install into every host found
habitus doctor
```

> [!NOTE]
> **Codex users:** after installing, type `/hooks` in Codex once and approve the Habitus hooks.

Now talk to your agent as usual. Routines take a few weeks of data to form, and until then Habitus only keeps its ledger and stays quiet. Memory works from day one: see what is stored with `habitus memory tree`, and query it with `habitus recall "<question>"`. Every option is listed, with comments, in [`habitus/config/example.yaml`](habitus/config/example.yaml).

## Memory

After each turn, a background job reads it together with the existing cards it touches; the model proposes changes, and code checks their format and source before any card is written. Tool know-how comes only from tool calls that really happened and returned a result. When you speak, the service reads the directory overviews, then the full cards, and hands the useful ones to the agent. Cards hold "how things are and how to do them from now on"; "what happened" belongs to the prediction side.

## Documentation

| Doc | What is in it |
|---|---|
| [Architecture](docs/architecture.md) | How prediction, routines, reminders and memory work, with a worked example |
| [Plugins and command line](docs/plugins-and-cli.md) | What each hook does, the injection format, resending, environment variables, the full command reference |
| [HTTP API](docs/http-api.md) | Endpoints, features, error codes |
| [`example.yaml`](habitus/config/example.yaml) | Every configuration option with its default (comments in Chinese) |

## Status

Habitus is **early-stage (0.1)**.

- The prediction layer is being rebuilt; prediction is currently off by default.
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
