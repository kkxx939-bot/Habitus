# Architecture

English | [中文](architecture.zh-CN.md) · [← README](../README.md)

This page explains how Habitus is built, at the level that changes rarely. Exact steps, defaults and field names live in the code, in [`habitus/config/example.yaml`](../habitus/config/example.yaml) and in [`docs/agents/`](agents/).

## The big picture

Habitus is one local process, `habitus-server`, plus thin plugins inside each coding agent (the "host"). Everything the plugins send arrives as a conversation transcript. Two consumers read the same transcript:

- **Memory**: distills who you are, how you like things done, the named things you work with and the tools you use, and hands them back to the agent when you speak.
- **Behavior and prediction** (off by default): records one behavior per turn, learns each day how likely each behavior is at each moment, keeps a nightly reminder table (your own line and which behaviors may be reminded), and, when a behavior's likelihood reaches the line during the day, decides whether it may be said; what may be said goes into the reminder outlet, and the agent asks you on your next message. Reminders need the prediction layer (`foresight.enabled`), which is off by default.

```mermaid
flowchart TD
  HOST["Host plugin"] -->|"transcript after each turn"| SRC[("Conversation source")]
  SRC --> CONV["Conversation layer<br/>live → segments → summaries"]
  CONV --> JOB["Memory job<br/>Memory Editor"]
  JOB --> CARDS[("Cards<br/>profile · preferences · entities · tools")]
  CARDS --> RECALL["Recall<br/>list → pick → find → judge"]
  RECALL -->|"when you speak"| HOST

  SRC --> LANE["Session lane<br/>describe the turn · pick a word"]
  LANE --> LOOP["Reduction loop, one per lane<br/>measure gaps → reduce → look at generation"]
  LOOP --> OCC[("Occurrences and gaps")]
  OCC --> GEN["Daily generation<br/>weight tables · reminder table · cards"]
  LOOP -->|"once a day"| GEN
  GEN --> TABLES[("Weight tables")]
  GEN --> RECORDS[("Habit and relation cards<br/>records only")]
  TABLES --> DAY["Daytime gate<br/>may it be said?"]
  LANE -->|"each recorded turn"| DAY
  DAY -->|"what may be said"| OUT
  OUT["Reminder outlet"] -->|"claimed on your next message"| HOST
```

Only one kind of model is used anywhere: a chat model, through either the OpenAI Chat Completions or the Anthropic Messages protocol. There is no embedding model, vector index or reranker.

## One tree on disk

Everything a person might want to read lives in a single Markdown tree under `<storage root>/habitus/` (default `~/.habitus/habitus/`), addressed as `habitus://<path>`. The root holds exactly nine entries:

| Entry | What it is | Who writes it |
|---|---|---|
| `profile.md` | Who you are: role, background, stable abilities | Memory Editor |
| `preferences/{topic}.md` | How you choose: style, format, workflow, tool preferences | Memory Editor |
| `entities/{category}/{name}.md` | Things with a stable name you will come back to | Memory Editor |
| `tools/{tool_name}.md` | Stable know-how from real tool calls | Memory Editor |
| `occurrences/<lane>/YYYY/MM/DD/` | One record per behavior (append-only) | Reduction |
| `gaps/<lane>/YYYY/MM/DD/` | Stretches that were not observed, or not understood | Reduction |
| `habits/<lane>/<word id>.md` | How often each behavior happens | Daily generation |
| `reminders/<lane>/` | Reserved for reminder records | Nothing writes it yet |
| `relations/<lane>/<word id>.md` | One card per word: what makes it more or less likely | Daily generation |

`<lane>` is `session` (your conversations with the agent) or `physical` (behavior from wearables). Every file has the same shell: a Markdown body plus one trailing `HABITUS_FIELDS` JSON comment with the structured fields. Habit and relation cards are **records only**: they are written so you can see what the system knows, and no computation reads them back. `reminders/<lane>/` is only a reserved name for now.

Working state lives next to the tree, not in it: the conversation layer, memory jobs, each lane's vocabulary, and per lane the concepts, weight tables, reminder table records, completion marks and generation reports, the model queue, the daytime line-reached records and the reminder outlet's transfer state.

## Conversation layer

- **Turns.** A turn is the host's turn: from your opening message to the agent's final reply. Anything you say in between (answering a question, adding a sentence, telling it to stop) belongs to the same turn.
- **Live → segments.** Messages are appended to a per-conversation `live.jsonl`. When a turn ends, retention checks whether capacity thresholds are met and seals eligible prefixes into immutable **segments**; explicit flush or idle timeout also seals the conversation (closing an incomplete idle turn with an interruption record first). Over-long turns are cut into several segments at safe points; a tool call is never separated from its result.
- **Summaries.** Each segment gets a summary; summaries are later folded into range summaries and then archive summaries. Summaries are process history, not memory.
- **Raw text is short-lived.** A segment's raw text is released 10 days after its memory job finishes.
- **No raw payloads.** Images and other media are replaced by a placeholder (type, size, sha256) in the plugin; oversized text tool results are reduced to a deterministic synopsis before they are stored.

## Memory

**Writing.** Each sealed segment becomes one memory job. Jobs for one storage root run strictly in order.

1. The Memory Editor reads the segment and the existing cards it may touch. It always reads `profile.md` and the cards of the tools called in the segment; the preference topics and entity names are listed in its input, and it can list a directory, search card text literally or read cards for a few rounds.
2. The model proposes candidates: new or updated cards, merges, deletions, links. It never writes paths, versions or timestamps.
3. Code validates every candidate against the card schema and against the source. A `tools/` card must come from a tool call that really happened, with a result. Failing candidates go back to the model for one repair round; anything still failing is dropped, not written.
4. Code decides the final file for each candidate and writes the cards, each file atomically, after checking that nothing changed underneath. A job that keeps failing is marked failed after bounded retries, and later jobs go on.

Cards describe *how things are now and how to do them*, not *what happened in this conversation*. "What happened" is the behavior side's job.

**Directory overviews.** Every card directory has a template-built `.overview.md` (one line per card) and `.abstract.md` (one line per directory). No model writes them.

**Recall.** One entry point, four steps:

1. **List** (no model): read the overviews, ordered from hot to cold.
2. **Pick** (one model call): given your message and the recent conversation, choose which cards to read, and whether to look up turn records or conversation summaries by date and keyword.
3. **Find** (no model): read the chosen cards in full plus one hop of linked cards; run the lookups.
4. **Judge** (one model call): is this enough? Keep only the material actually used. If not enough, go round once more.

The whole recall has a time limit (12 s by default, under the plugin's 15 s). When called with strict workspace scoping (the default for all six host plugins), recall filters cards and summaries to the active workspace (excluding `tools/` cards by default), and for small workspaces within `hot_direct_max_cards` can preload cards directly and skip the first Pick call. If the model is unavailable, strict workspace-scoped auto-recall fails closed (returning empty context), while unscoped recall falls back to returning only the profile with the reason.

**Hot and cold.** Cards that recall keeps using stay hot; cards never used cool down and are eventually compacted or retired.

## Behavior side

- **Session lane.** For every turn, the model makes two calls: one describes the turn (name, goal, summary, steps), one picks a **word** for it from a vocabulary (plus an optional cross-session thread verifier call when `kinds_cross_session_mode` is `shadow` or `active` and candidate threads exist). A turn with no message from you (a background task coming back) is recorded as "not a task" without calling the model.
- **Vocabulary.** Each lane ships a fixed vocabulary of short behavior names in up to three levels (279 words for the session lane, 223 for the physical lane), e.g. "write docs → weekly report". The model may grow a more specific word under the one it picked. A word is used downstream once it has been picked on two different days, and drops out after 20 days without being picked (extended to 35 days for established words with an active span of at least 5 days). Besides a word, a turn can be "not a task", "continues an earlier task", "a task not in the vocabulary" or "undecided"; none of these are predicted.
- **Reduction loop.** Each lane has one reduction loop. Every round (every 5 minutes by default) does three things in order: (1) session lane only: if the last moment the system is known to have been watching is more than 30 minutes ago (`behavior.unwatched_tolerance_seconds`; the lid was closed, the machine was off, the service was not running), write that stretch as a "not observed" gap; (2) reduce: seal judgements and publish them as append-only occurrence files, and turns it could not write become "not understood" gaps; (3) take a look at today's generation (only when the semantic tree is on). Gaps matter: a missed behavior during a gap is "unknown", not "didn't happen".
- **Physical lane.** Same tree, same downstream, separate everything: the two lanes never see each other. It does not measure "not observed" itself (whether anyone was watching is up to the upstream source), and there is no endpoint yet for sending physical data in.

## Daily generation: weight tables and cards

Once a day, when there is no completion mark for today yet, every day up to yesterday is sealed and no unreduced gap starts before today, the lane's reduction loop runs a **generation**. It needs no model. Ten steps, in this order: reload holiday data → wrap up retries → read the series → count the words in use → semantic tree (sync the vocabulary, compute recurrence) → weight tables → reminder table → relation cards → habit cards → completion mark. Only reading the series and writing the mark must succeed; if another step fails, the generation still completes and that step is marked as degraded with the reason.

- **Concepts.** One behavior concept per word in use. Nothing else.
- **Weight tables** (`habitus.scene.weights/v3`). For every word, a batch Pure-L2 CCD logistic regression with active-day exponential decay plus full-segment Empirical Bayes tail-survival curves (`survival` for stretch 1 and `survival_repeat` for stretch 2+, estimated strictly from natural completions), trained from scratch on all history up to yesterday and rewritten whole each generation. A word's day is cut causally into stretches: the first starts when the day starts, and each time the word itself is done the next one starts. At each moment in a stretch, the table turns what is known at that moment (which other words have been done today, whether this word was done yesterday or in the past 2–7 days, how long since last time, the weekday, the day type, and the time-of-day tail survival) into how likely the word is to be done in this stretch.
- **Reminder table** (`habitus.scene.gate/v2`). For each day from the one after the latest readable record up to yesterday (normally just yesterday, with a 2-day lookback replay when late explicit feedback arrives), using the latest weight table trained only on days before that day, the generation settles that day with the minimalist gate: starting from the previous night's per-word states (`offset` and `muted_until`) and the calibrated base threshold (`0.90 - scene.gate.target`, 0.70 for target 0.20, 0.75 for 0.15, 0.65 for 0.25), it books every stretch against each word's effective threshold `min(ceiling, base + offset)`, updates per-word soft offsets and independent explicit-rejection cooldowns (`scene.gate.reject_cooldown_days`, 7 days by default), and writes the day's accounts and that night's table to one file per day. Only the counts go into the generation report; the latest readable record is never pruned, because the next night continues from it. During the day the hook reads the latest record from before that day, never one for that day itself.
- **Relation cards and habit cards.** Each word that has been done gets a relation card listing what makes it more and less likely (only signals seen in at least `scene.weights.card_min_segments` stretches, 10 by default), and each word that has been in use gets a habit card with how often it happens. Both are records only.

## Prediction and reminders

For the complete mathematical specification, causal segmentation rules, gate settlement transitions, and configuration reference, see [Prediction and Reminder Algorithm](prediction-algorithm.md).

- **What exists today.** During the day, every time the session lane records a turn, it checks each word's open stretch against the latest weight table (evaluating live time-of-day survival at the current local clock) and the latest reminder table from before that day (calibrated base line plus per-word soft offset and rejection cooldown). When a stretch reaches its word's effective threshold and the user is not currently doing it, the gate decides whether it may be said (done often enough before, not at the daily limit, not in rejection cooldown) and one line with that verdict is appended. What may be said goes into the reminder outlet as the existing sentence for that word ("该写周报了"), held until the end of that day and taken back when it should no longer be said (you did it, it dropped below threshold, or it was already said today). This runs only when both the semantic tree and the prediction layer (`foresight.enabled`, off by default) are on, and only for the session lane.
- **Reminder outlet.** A host claims reminders on your next message (`POST /api/v1/reminders/claim`), and the agent asks you with the host's own question tool. Whichever session claims a reminder first holds its lease; when the transcript confirms the question was actually asked, the outlet projects a line to the per-day `said` log and appends audit/feedback events (`published`, `claimed`, `asked`, `responded`, `expired`) to the per-day `feedback` log. Explicit user replies (`负` / `已做`) decouple gate penalties and 7-day rejection cooldowns from incidental behavior.
- **Acted on because of a reminder.** Each night the generation reads the said and feedback logs and marks the times you did something only after being reminded of it: they no longer count as doing it on your own or enter natural survival curves, while the weight table can still learn from them (via `scene.weights.learn_reminded`) and the gate books them as said right unless explicitly rejected. This happens only with the prediction layer on, and both logs are kept for good.
- **Not built yet.** Turning a word into a better-worded question, and using a model to predict.

## Worked example: the weekly report on Thursday afternoon

1. On several Thursday afternoons you ask the agent to write this week's report into `docs/weekly/`. Each turn is sent to the service after it ends.
2. **Memory** may write a preference (where reports go, how they are written) if the conversation shows it is how you always want it. "It's Thursday and you haven't written it" is not memory's business.
3. **Session lane** describes each turn and picks the word "weekly report". On the second Thursday the word has been picked on two different days, so the next generation puts it in use.
4. **Generation.** The weight table for "weekly report" learns that on Thursdays, and when about a week has passed since last time, the report is likely; the relation card for "weekly report" lists Thursday among the signals that make it more likely, and the habit card shows it about every 7 days.
5. **Reminder table.** On Friday the generation looks back at Thursday with the weight table trained before Thursday and Wednesday night's reminder table. Say that in the stretch where you wrote the report, the likelihood first reached its threshold at 14:30 and you wrote it at 16:00: that moment, the answer (done) and the account go into Thursday's record, updating that word's soft offset if elevated.
6. **During the day.** On a later Thursday, after one of your turns is recorded, the session lane sees that "weekly report" has just reached the line of the latest reminder table from before that day, is not currently in progress, and passes the gate (occurrences, daily cap, no active rejection cooldown). It appends a line to that day's daytime record and publishes an opportunity to the reminder outlet; on your next message (once behavior analysis is caught up), the host claims it and instructs the agent to finish your current task first, then ask you with the four fixed choices.

## Where models are called

| Place | Calls | What the model decides |
|---|---|---|
| Memory job | summary + extraction (with a bounded read loop and one repair round) | What to remember and how to phrase it |
| Recall | pick + judge (at most two rounds) | What to read, what is enough |
| Session lane | describe + pick a word, per turn (plus optional cross-session verifier in `shadow` / `active` mode) | What this turn was |

Everything else, including generations, weight tables, the reminder table, paths, versions and validation, is plain code.
