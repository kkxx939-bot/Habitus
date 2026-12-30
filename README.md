<p align="center">
  <img src="docs/assets/banner.png" alt="Habitus: coding agents that notice what's due but not done" width="820">
</p>

<p align="center">
  <a href="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml"><img src="https://github.com/kkxx939-bot/Habitus/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/kkxx939-bot/Habitus?color=111111" alt="License"></a>
  <img src="https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-111111" alt="Python 3.12 | 3.13 | 3.14">
  <img src="https://img.shields.io/badge/node-%E2%89%A518%20(22.15%2B%20all%20hosts)-111111" alt="Node >= 18 (22.15+ for all hosts)">
</p>

<p align="center">
  <a href="docs/architecture.md"><b>Architecture</b></a> ·
  <a href="docs/prediction-algorithm.md"><b>Prediction Algorithm</b></a> ·
  <a href="docs/plugins-and-cli.md"><b>Plugins & CLI</b></a> ·
  <a href="docs/http-api.md"><b>HTTP API</b></a> ·
  <a href="README.zh-CN.md"><b>中文</b></a>
</p>

---

**Habitus** is a local-first behavior prediction and long-term memory system for coding agents. It learns **how you work** (workspace-scoped Markdown memory) and **when you tend to do recurring tasks** (personal statistical behavior patterns), then lets your agent ask before acting when a recurring task looks due and hasn't happened yet.

Works with **Codex**, **Claude Code**, **OpenCode**, **pi**, **ZCode**, and **DeepSeek Harness**. No vector database or embedding model required — one chat model is all it uses.

## A day with Habitus

*Illustrative workflow — exact phrasing and UI depend on the host.*

Suppose you regularly ask your coding agent to write a weekly report on Thursday afternoons, saving it under `docs/weekly/` in a consistent layout. Over time, Habitus learns two separate things from your turns:

- **How you work (Memory):** your report path, format, and preferences become human-readable Markdown cards.
- **When it tends to happen (Prediction):** your past behavior history, weekdays, calendar day types, elapsed intervals, and time-of-day patterns are trained into a local statistical model.

On a later Thursday, you are working with your agent on another task and the weekly report hasn't appeared yet. Once the gate decides it is worth speaking up, the agent finishes your current task first and then asks lightly:

> **该写周报了** *(Time to write your weekly report)*
>
> `现在就做` (Do it now) · `这次不用` (Not this time) · `知道了` (Noted) · `已经做过了` (Already done)

If you pick **Do it now**, the agent can pull relevant project memory via Habitus's workspace recall MCP tool and get started; if you pick **Not this time**, Habitus raises that behavior's threshold and pauses reminders for it for 7 days.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/how-it-works-dark.png">
    <img src="docs/assets/how-it-works.png" alt="How it works: after each turn the plugin sends the conversation to the local Habitus service; the prediction side records each turn, updates behavior patterns and the reminder gate daily, evaluates after each recorded turn whether something due is on the line, and asks after your current task when worth asking; the memory side writes Markdown cards and injects workspace-scoped cards when you speak" width="900">
  </picture>
</p>

## Highlights

- **From remembering to noticing what's missing.** Beyond long-term memory, Habitus tracks recurring behaviors from your actual turns and speaks up only when a familiar pattern looks due and hasn't happened.
- **Knows when to stay quiet.** Prediction scores and reminder decisions are separated. Even a high score stays silent unless the behavior has enough natural history, isn't already in progress, hasn't hit its daily cap, and isn't in rejection cooldown.
- **Asks after your current task, with real feedback.** The plugin instructs the agent to finish your current task first, then present four fixed choices via the host's question tool (or Habitus's built-in tool on `pi`). Reminders count as "said" only when the transcript proves the agent actually asked — not merely when claimed.
- **Separates natural habits from reminded actions.** Actions attributed to a reminder (unless overridden by timely explicit rejection or already-done feedback) are marked separately and excluded from natural occurrence counts and natural time-of-day survival curves (whether they still feed weight training is configurable via `scene.weights.learn_reminded`).
- **Workspace-scoped Markdown memory & MCP.** Profile, preferences, entities, and verified tool know-how live as plain Markdown files under `~/.habitus/habitus/`. Auto-recall across all six hosts enforces strict workspace scoping by default, and `habitus mcp` exposes `habitus_recall_workspace` over stdio MCP.
- **Local service, clear boundaries.** The service binds loopback only, strips recognizable media payloads to placeholders, and never blocks your prompt if it is down.

## How prediction works

1. **Record.** Each turn where you spoke is summarized and mapped to a behavior word (e.g., "weekly report"). Background notifications without your input are recorded as non-tasks rather than behavior occurrences.
2. **Learn (daily).** Once a day, without calling any LLM, Habitus retrains per-word statistical models from history up to yesterday and updates each word's reminder gate state, habit card, and relation card. Stretches longer than the configured tolerance (30 minutes by default) when the machine was asleep or the service was not running are recorded as unobserved gaps ("unknown", not "missed").
3. **Check (after each recorded turn).** Whenever the session lane records a turn, it evaluates open behavior stretches at the current local clock against the latest weight table and prior-day reminder gate.
4. **Ask (after your current task).** Eligible reminders enter the reminder outlet and can be claimed on your next message (deferred while behavior analysis is still catching up). The agent completes your main task first, then asks about any still-open reminders.
5. **Settle & adapt.** Transcript evidence verifies what was actually asked and how you answered. Nightly settlement updates soft per-word thresholds and explicit rejection cooldowns.

Habitus targets recurring behavior shaped by schedules or habits; one-off tasks are out of scope. See [Architecture](docs/architecture.md) for the full design and worked example.

## When will it speak up?

A high prediction score alone does not trigger a reminder. Under default settings (`habitus.scene.gate/v2`):

- **Natural history floor:** a behavior must have occurred naturally at least **5 times** before today (`min_occurrences: 5`).
- **Adaptive threshold:** starts from a calibrated score line (`0.70` for default `target: 0.20`, ceiling `0.95`) plus a per-word soft offset that rises (`+0.08`) after false alarms and eases back (`-0.08`) after accurate predictions.
- **Not while you're doing it:** suppresses reminders for behaviors active within the last **15 minutes** (`doing_now_minutes: 15`).
- **Daily cap:** at most **1 reminder per behavior per day** (`daily_limit: 1`).
- **Rejection cooldown:** choosing **Not this time** (`这次不用`) raises the offset and pauses reminders for that behavior for **7 days** (`reject_cooldown_days: 7`). Choosing **Already done** (`已经做过了`) avoids penalizing the threshold and masks that stretch from training.

Reminders are delivered strictly inside your turns with the agent — Habitus does not push background alarm notifications while you are away.

## Quick start

You need **Python ≥ 3.12**, **Node.js ≥ 18** (**22.15+ recommended** if you use all hosts: ZCode requires Node ≥ 22.13 for unflagged `node:sqlite`, and DeepSeek Harness compressed logs require Node ≥ 22.15), and any OpenAI Chat Completions or Anthropic Messages compatible chat model (cloud API key or a local model without a key).

```sh
# 1. Local Python service (not on PyPI yet; install from GitHub)
pip install "habitus[server] @ git+https://github.com/kkxx939-bot/Habitus"

# 2. CLI and host plugins (npm)
npm install -g habitus

# 3. Configure chat protocol, base URL, model, optional API key, and time zone
habitus-server init --no-start
```

<details>
<summary>Want the CLI built from the exact same repository checkout?</summary>

```sh
git clone https://github.com/kkxx939-bot/Habitus.git
cd Habitus
python -m pip install ".[server]"
(cd plugins && npm pack)
npm install -g ./plugins/habitus-*.tgz
```

</details>

**Turn on prediction (optional, off by default).** Add these three sections to `~/.habitus/config.yaml`:

```yaml
behavior:
  primary_subject: "me"   # any non-empty identifier enables behavior recording
scene:
  enabled: true           # requires behavior
foresight:
  enabled: true           # requires scene
```

Start the service and install host plugins (skip plugin install inside `init` if running step 5 manually):

```sh
# 4. Run the service in the foreground (http://127.0.0.1:8787)
habitus-server serve

# 5. In another terminal: install plugins and verify setup
habitus plugin install --harness codex   # repeat --harness, or omit to install into every detected host
habitus doctor
```

> [!NOTE]
> **Codex users:** run `/hooks` once inside Codex to approve the Habitus hooks. Reminders also require a Codex mode where the question tool (`request_user_input` in CLI or `request_user_input_async` in Desktop) is available (`habitus doctor` checks the CLI feature and warns if not).

Long-term memory starts working as soon as conversation segments seal (checked when a turn ends once capacity thresholds are met, or on explicit flush / idle timeout where incomplete turns are closed with an interruption record first). Browse cards with `habitus memory tree`, run an unscoped search with `habitus recall "<question>"`, or connect MCP clients with `habitus mcp`. Configuration options and comments live in [`habitus/config/example.yaml`](habitus/config/example.yaml).

## Supported agents

| Host | `--harness` | Integration | Current verification status |
|---|---|---|---|
| OpenAI Codex | `codex` | Hooks + MCP | ⚠️ Reminders & memory live-tested pre-rework; re-test pending |
| Claude Code | `claude-code` | Hooks + MCP | ⚠️ Memory live-tested pre-rework; re-test pending |
| pi | `pi` | In-process extension (registers `ask_user` + recall) | ⚠️ Checked against pi 1.3.0 loader pre-rework; re-test pending |
| OpenCode | `opencode` | In-process plugin | 🧪 Integrated, not yet live-tested |
| ZCode | `zcode` | Shared with Claude Code plugin (Node ≥ 22.13) | 🧪 Integrated from v3.15.1 source, not yet live-tested |
| DeepSeek Harness | `dsh` | Hooks + session logs (Node ≥ 22.15 for `.zst`) | 🧪 Integrated from 0.2.1-rc.2 source, not yet live-tested |

Sub-agent sessions and non-interactive runs (`claude -p`, Agent SDK, `codex exec`) are skipped automatically. See [Plugins and command line](docs/plugins-and-cli.md) for per-host hooks, limits, and MCP details.

## Memory & behavior records

Everything meant to be readable lives as plain Markdown under `~/.habitus/habitus/`:

```text
~/.habitus/habitus/
├── profile.md            # who you are: role, background, stable abilities
├── preferences/          # style, workflow, and project/global preferences
├── entities/             # named projects, people, and systems you return to
├── tools/                # tool know-how grounded in real successful tool calls
├── occurrences/session/  # append-only per-turn behavior records
├── gaps/session/         # unobserved or unreadable stretches
├── habits/session/       # human-readable behavior frequency & typical intervals
└── relations/session/    # human-readable signals making each behavior more/less likely
```

Memory writing runs per sealed conversation segment: the model proposes card changes, deterministic code validates schema and tool-call provenance (with one repair round if invalid), and valid cards are written atomically. `habitus memory tree` browses the first four long-term memory directories; `habits/` and `relations/` are read-only derived Markdown records generated daily so you can inspect what the statistical model actually learned.

## Under the hood

Habitus splits responsibility cleanly: **an LLM interprets what happened in each turn, a local statistical model learns your behavior patterns, and deterministic rules decide when to speak.**

Every night, `habitus.scene.weights/v3` retrains per-word regularized logistic regression (active-day exponential decay + cyclic coordinate descent) paired with 6-bucket Empirical Bayes tail-survival curves (separate for first and repeat occurrences within a day), combining today's completed behaviors, recent history, elapsed days, weekday, local calendar day type, and time of day. `habitus.scene.gate/v2` then maintains per-word thresholds and explicit-rejection cooldowns separately from the score model. See [Prediction and Reminder Algorithm](docs/prediction-algorithm.md) for the full mathematical formulation, causal segmentation rules, and attribution mechanics.

## Privacy & data

- **Local by default:** `habitus-server` binds loopback only; memory cards, behavior logs, and statistical training all stay on your machine.
- **Model boundary:** conversation understanding, memory extraction, and recall judgment send relevant text to whichever chat model you configured. If you use a cloud API, that text goes to the provider; you can also point Habitus at a local OpenAI/Anthropic-compatible server with no API key.
- **Media & telemetry:** plugins replace recognizable media payloads (images, base64, `data:` URLs) with size/hash placeholders, but do not automatically redact secrets inside plain text. Optional OTLP tracing is configurable under `observability.tracing`.

## Status & limitations

Habitus is **early-stage (`0.1`)**:

- **Prediction & reminders:** the v3 weight model, v2 gate, reminder outlet, and transcript-verified feedback loop are implemented and verified end-to-end by automated tests (including a 72-night causal seam test), but remain **off by default and experimental**. Cross-user real-world accuracy benchmarks and post-rework live host re-tests are still pending.
- **Distribution & language:** the Python service is not on PyPI yet; CLI help/messages mix Chinese and English, and default reminder wording/options emitted by the server are currently Chinese (`该<词>了` + four Chinese choices).
- **Physical lane:** runtime ingestion (`deliver_physical`) exists internally, but there is no public HTTP endpoint for wearable/physical data yet.
- **Holiday calendars:** built-in holiday files cover mainland China and Singapore for 2025–2026; supply a custom directory via `locale.calendar_path` for other regions or years.

## Documentation

| Doc | What is in it |
|---|---|
| [Architecture](docs/architecture.md) | Full design of memory, behavior, weights v3, gate v2, and reminder outlet |
| [Prediction and Reminder Algorithm](docs/prediction-algorithm.md) | Mathematical specification of Pure-L2 CCD, 6-bucket EB tail survival, causal segmentation, gate v2, and attribution |
| [Plugins and command line](docs/plugins-and-cli.md) | Host hooks, injection format, outbox/resending, MCP, env vars, CLI reference |
| [HTTP API](docs/http-api.md) | Loopback endpoints, negotiated features, error codes |
| [`example.yaml`](habitus/config/example.yaml) | Configuration template and parameter notes (in Chinese) |

## Contributing

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt && uv pip install --python .venv -e . --no-deps
bash scripts/ci.sh        # lint, format, mypy, pyright, Python and Node tests
```

CI runs the Python test matrix on macOS, Linux, and Windows across Python 3.12, 3.13, and 3.14, runs the Node 22 plugin suite on all three operating systems, and runs a separate 72-night full prediction + gate seam job. Plugins live in [`plugins/`](plugins/) (see [its README](plugins/README.md)). Before editing a module, read [`AGENTS.md`](AGENTS.md) and the matching guide under [`docs/agents/`](docs/agents/).

## License

[Apache-2.0](LICENSE). The plugins for DeepSeek Harness (MIT), OpenCode (MIT), pi (MIT), and ZCode (Apache-2.0) are written only against their public plugin/hook interfaces and session formats; none of their code is included.
