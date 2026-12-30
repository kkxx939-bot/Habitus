# Prediction and Reminder Algorithm

English | [中文](prediction-algorithm.zh-CN.md) · [← Architecture](architecture.md) · [← README](../README.md)

This document specifies Habitus's behavior prediction and reminder system directly from the current codebase: its statistical model, strict causal segmentation, reminder gating, delivery outlet, and transcript-verified feedback attribution loop. While the chat model handles upstream per-turn summarization and behavior-word selection, all downstream daily generation, weight training, probability scoring, and gate settlement run locally with **zero LLM calls** and deterministic replay.

> In one sentence: Habitus learns the contextual conditions and time-of-day distributions of each recurring behavior from the user's past sequence, re-evaluates open segments after each recorded turn, filters interruptions through an independent reminder gate, and attributes outcomes from transcript-verified display and explicit user responses.

---

## 1. Objective and System Overview

### 1.1 What the System Predicts

For each behavior word $w$, Habitus independently estimates one question:

> Given past behavior history, today's calendar context, and the events already observed in the current segment up to time $t$, will the user directly perform behavior $w$ during the remainder of today's **current segment**?

The prediction unit is **word × local day × segment number × moment**. A behavior can occur multiple times per day: the first occurrence of the day and subsequent repeat occurrences share the word's logistic regression weights, while using separate time-of-day tail-survival curves.

### 1.2 Three Capability Boundaries

1. **Recurring behaviors only:** Habitus does not model arbitrary one-off deadlines, explicit to-do items, or verbal promises; behaviors without recurring history are naturally held back by the natural-occurrence floor and probability threshold.
2. **Unobserved stretches are not misses:** Sleep, shutdown, or stopped-service intervals are recorded as unobserved gaps (`gaps/`); unfinished segments fully covered by gaps are labeled `UNKNOWN`, never negative examples.
3. **Reminded attribution is isolated:** Occurrences completed after a reminder are attributed separately from natural habits so the system does not mistake its own reminders for organic frequency or natural timing.

### 1.3 End-to-End Data Flow

```mermaid
flowchart TD
  T["Session transcripts"] --> D["Session lane: describe turn and pick word"]
  D --> R["Reduction: occurrences and gaps"]
  R --> G["Daily offline generation (10 steps, 0 LLM)"]
  G --> W[("Weight table v3<br/>Pure-L2 CCD + 6-bucket tail survival")]
  G --> M[("Gate table v2<br/>Calibrated baseline + per-word offset/cooldown")]

  D -->|"after each recorded turn"| DAY["Daytime evaluation (DaytimeGate)"]
  W --> DAY
  M --> DAY
  DAY --> GATE["Active check (doing_now) + 4-stage gate"]
  GATE -->|"SAY and unsaid in segment"| OUT["ReminderOutlet"]
  OUT -->|"claim with 30-min lease"| HOST["Coding agent finishes main task, then asks"]
  HOST -->|"transcript evidence"| EV["asked -> said log & responded audit log"]
  EV -->|"24h retention + 2-day replay + attribution"| G
```

### 1.4 Why Scoring, Gating, and Delivery Are Separated

Prediction is intentionally split into three independent layers:

| Layer | Question answered | Primary implementation |
|---|---|---|
| **Probability model (Weight table v3)** | How likely is behavior $w$ to happen in the rest of this segment? | `habitus/scene/weights/training.py`, `model.py`, `progress.py` |
| **Reminder gate (Gate table v2)** | Even if likely, is it worth interrupting the user right now? | `habitus/scene/weights/gate.py`, `gate_model.py`, `gate_day.py` |
| **Delivery outlet & evidence** | Which active session should receive it, and was it actually asked? | `habitus/runtime/foresight_outlet.py`, `foresight_feedback.py`, `foresight_observe.py` |

This separation gives three key properties:
- When the user rejects a reminder ("Not this time"), Habitus raises the word's reminder threshold and enters a cooldown without distorting the underlying occurrence probability.
- Weight training, scoring, and nightly gate settlement are pure functions that replay deterministically without any model calls.
- Publication (`published`), claiming (`claimed`), transcript-verified display (`asked`), user responses (`responded`), and expiration (`expired`) are tracked separately so a claimed-but-never-asked reminder is never counted as "said".

### 1.5 Daily Offline Generation and Storage Layout

When today has no completion mark yet, the calendar has not moved backwards, every day through yesterday is finalized, and no unreduced gap starts before today, the reduction loop triggers daily generation (no fixed midnight cron, 0 LLM calls) across 10 ordered steps (`habitus/runtime/generation_steps.py`):

1. `calendar` — reload holiday/workday calendar data;
2. `retry` — close the retry backlog through yesterday (no model calls);
3. `series` — read events and gaps before today (**required**);
4. `active` — update active, exited, and deleted vocabulary status;
5. `scene` — synchronize behavior concepts (parent-child hierarchy) and recurrence stats;
6. `weights` — retrain the weight table from scratch through yesterday (`habitus.scene.weights/v3`);
7. `gate` — settle or replay gate tables (`habitus.scene.gate/v2`) and reconcile against daytime logs;
8. `relation_cards` — write human-readable relation cards (records only, never read by prediction);
9. `habits` — write human-readable habit cards (records only, never read by prediction);
10. `mark` — write today's completion mark (**required**).

Feature flags form a strict dependency chain: non-empty `behavior.primary_subject` (behavior recording) → `scene.enabled: true` (semantic layer, offline weight tables and gate tables) → `foresight.enabled: true` (session-lane daytime evaluation, reminder outlet, `said` log, and `feedback` log). On-disk paths:

```text
<scene_root>/<lane>/weights/<lane>/<cutoff-day>.json     # Weight table v3 (habitus.scene.weights/v3)
<scene_root>/<lane>/gate/<lane>/<settled-day>.json       # Gate table v2 (habitus.scene.gate/v2; day ledger + night table)
<foresight_root>/<lane>/gate/<day>.jsonl                 # Daytime reach log (habitus.daytime_gate/v2)
<foresight_root>/<lane>/said/<day>.jsonl                 # Transcript-verified "said" log (habitus.said/v1)
<foresight_root>/<lane>/feedback/<day>.jsonl             # Lifecycle audit log (habitus.reminder_event/v1)
<foresight_root>/<lane>/outlet/                          # Open queue, active claims, sequence state
```

---

## 2. Input Representation and Strict Causal Segmentation

### 2.1 Event Merging and Unobserved Gaps

Before segmentation, raw events go through two normalization steps (`habitus/scene/weights/moments.py`, `habitus/temporal/merge.py`):

1. **Adjacent-start chained merging:** Events with the same behavior word are sorted by UTC `started_at`. Adjacent events satisfying

   $$
   t_i^{\text{start}} - t_{i-1}^{\text{start}} \le 2700\text{ s}
   $$

   merge into one `Occurrence` (`temporal.merge_window_minutes: 45`, derived `2700` seconds). Because the check is pairwise between adjacent starts, events at `09:00`, `09:40`, and `10:20` chain into a single occurrence. The merged occurrence inherits the first member's `started_at`, `day`, and `reminded` flag, takes the maximum UTC `last_seen`, deduplicates `parents`, and keeps the raw `members`. Unclassified events (`word = None`) are never merged.
2. **Unobserved gaps:** All three gap kinds (`UNREADABLE`, `ERROR`, `UNOBSERVED`) that remain after series-layer recovery resolution convert into `Unseen(started_at, ended_at)`. For the session lane, unobserved gaps are recorded when elapsed time strictly exceeds `behavior.unwatched_tolerance_seconds = 1800` (30 minutes).

> Keep two windows distinct: `temporal.merge_window_minutes = 45` merges clustered history events; `foresight.doing_now_minutes = 15` suppresses daytime reminders while an activity is in progress or just finished.

### 2.2 Asymmetric Parent-Child Hierarchy

The behavior vocabulary has up to three levels (e.g., "write docs → write weekly report"), and active ancestor IDs are attached via `parents`. When cutting segments for a parent word $w$:

- **Direct occurrence of $w$:** uses the merged occurrence, closes the current segment, and marks it completed;
- **Occurrence of a child of $w$:** also uses the merged occurrence to close $w$'s current segment, but labels the segment **`UNKNOWN`** (does not count as a direct `DONE` positive for $w$, does not increment `natural_count`, and does not set `first_natural` or `last_day`; it only contributes to daily count statistics for `usual_per_day`);
- **Any other unrelated word:** expands raw `members` to feed `TODAY_DID` context signals.

### 2.3 Strict Causal Segmentation

To guarantee that the score at moment $t$ uses only facts already known at $t$, each word's day is partitioned into causal segments:

```text
08:00       09:00  09:20       14:00  14:10       18:00
  │            │─────│            │─────│            │
First event   1st w              2nd w            Last observation
  ├── Seg 1 ───┤     ├── Seg 2 ───┤     ├── Seg 3 ───┤
      DONE               DONE             NOT_DONE
```

Let $t_{\text{day\_start}}$ and $t_{\text{day\_end}}$ be the earliest start and latest `last_seen` in the day's chain, and let $(a_1, l_1), \dots, (a_K, l_K)$ be the chronologically ordered target occurrences ($w$ or its children) with start $a_j$ and end $l_j$:

- Segment 1 opens at $u_1 = t_{\text{day\_start}}$;
- Segment $j$ closes at the target's **start time**:

  $$
  e_j = a_j
  $$

- The next segment opens at the target's `last_seen`, clamped so it never passes the next target's start and never moves backward:

  $$
  u_{j+1} = \max\Big(u_j,\; \min(l_j, a_{j+1})\Big)
  $$

  (with the inner $\min$ simply $l_K$ when $j = K$);
- The final segment ($K+1$) closes at $t_{\text{day\_end}}$ offline, or stays open (`ended_at = None`, `answer = None`) during daytime evaluation. Zero-width segments ($u_j = e_j$) are permitted.

**Anti-leakage and cold-start rules:**
- Non-final segments collect non-target completions in $[u_j, e_j)$, while the final segment collects $[u_j, e_j]$.
- A non-target event injects a `TODAY_DID` signal only when its `started_at` is $\ge u_j$; stale cross-segment events that started before the current segment never leak into the new segment's features (they may only advance the inference clock when clock advancement is enabled).
- **First-natural-day truncation:** Before a word's first natural occurrence (`first_natural is None`), earlier days emit no segments. On the day of its first natural occurrence, all segments up to and including that first natural completion are discarded, keeping only subsequent segments (preserving their original segment numbers and `done_before`).

### 2.4 Seven Active Signal Kinds

The codebase actively produces **7 binary signal kinds** (`habitus/scene/weights/moments.py`) and explicitly filters out two legacy kinds during training (`_DROPPED_KINDS = {"几号", "今天过了"}`, since time-of-day effects are modeled by tail survival):

| Signal kind (internal key) | Emitted when | Semantics & values |
|---|---|---|
| `SELF_YESTERDAY` (`自己昨天做过`) | Segment 1 open | Direct occurrence of $w$ yesterday |
| `SELF_DAYS_2_TO_7` (`自己前2–7天做过`) | Segment 1 open | At least one direct occurrence 2–7 days ago |
| `SELF_SINCE` (`自己离上次`) | Segment 1 open | Bucketed days since last direct occurrence (`scene.weights.gap_bands`) |
| `WEEKDAY` (`周几`) | Segment 1 open | Local day of week (Monday–Sunday) |
| `DAY_TYPE` (`日型`) | Segment 1 open | Calendar day type (workday/weekend/holiday) when available |
| `SELF_TODAY` (`自己今天做过`) | Segment 2+ open | `done_before < usual_per_day` ("below usual") vs `>=` ("reached usual") |
| `TODAY_DID` (`今天做过`) | Within segment | Deduplicated cumulative set of other behavior words completed in this segment |

With default `gap_bands = [1, 8, 17, 33]`, `SELF_SINCE` maps into 5 finite recency bands (`1 day / yesterday`, `2–8 days`, `9–17 days`, `18–33 days`, `>= 34 days`) plus a `never done` state.

### 2.5 Segment Outcomes and Gap Coverage

| Case | Segment answer |
|---|---|
| Direct natural occurrence of $w$ | `DONE` |
| Reminded occurrence of $w$ with `learn_reminded = true` | `DONE` |
| Reminded occurrence of $w$ with `learn_reminded = false` | `UNKNOWN` |
| Child occurrence closing parent $w$'s segment | `UNKNOWN` |
| Final segment unfinished with observable time | `NOT_DONE` |
| Positive-width final segment fully covered by `Unseen` spans | `UNKNOWN` |
| `(day, word, segment_number)` masked by valid "already done" feedback (`excluded_segments`) | `UNKNOWN` |

For a positive-width final segment $[u, e]$ of duration $L = e - u > 0$, overlapping `Unseen` spans are clipped to $[u, e]$ and unioned to total covered duration $U$:

$$
y_s = \begin{cases}
\text{NOT\_DONE}, & L > U \\
\text{UNKNOWN}, & L = U
\end{cases}
$$

For a zero-width final segment ($L = 0$), `_unfinished_answer()` returns `NOT_DONE` (still maskable to `UNKNOWN` by "already done" feedback), and nightly gating routes all zero-width segments into `NEVER_OPEN`.

---

## 3. Probability Model: Batch Pure-L2 CCD + 6-Bucket Empirical Bayes Tail Survival

The probability model (`habitus.scene.weights/v3`) combines a **full-history per-word logistic regression** with **hierarchical Empirical Bayes tail-survival curves**. Retraining from scratch each night removes online SGD ordering sensitivity and drift.

### 3.1 Active-Day Exponential Decay and Sample Weighting

For each word $w$, only segments with `answer ∈ {DONE, NOT_DONE}` and non-empty moments enter training. Let the unique sorted local days across those segments have ranks $r(d) \in \{0, 1, \dots, r_{\max}\}$. Segment $s$ receives active-day decay weight:

$$
a_s = \gamma^{r_{\max} - r(d_s)}, \qquad \gamma = 0.93
$$

If segment $s$ contains $M_s$ moments, each moment $m \in \{1, \dots, M_s\}$ receives equalized weight:

$$
q_{s,m} = \frac{a_s}{M_s}
$$

Key design reasons:
- **Active-day decay (not wall-clock decay):** taking two weeks off does not decay away pre-vacation habits;
- **$1/M_s$ normalization:** having many unrelated turns inside one segment never inflates that segment's weight relative to quieter segments.

### 3.2 Strictly Convex Objective, Gradient Derivation, and CCD Solver

With cumulative binary features $x_{s,m} \in \{0, 1\}^D$, label $y_s \in \{0, 1\}$, linear score $z_{s,m} = b + w^\top x_{s,m}$, and predicted probability $p_{s,m} = \sigma(z_{s,m}) = \frac{1}{1 + e^{-z_{s,m}}}$, each word solves a pure-L2 regularized weighted logistic regression (`habitus/scene/weights/training.py`):

$$
\min_{b, w} \; J(b, w) = \sum_{s} \frac{\gamma^{r_{\max} - r(d_s)}}{M_s} \sum_{m=1}^{M_s} \Big[\ln\big(1 + e^{z_{s,m}}\big) - y_s z_{s,m}\Big] + \frac{\lambda_b}{2} b^2 + \frac{\lambda}{2} \|w\|_2^2
$$

**This is standard weighted Binary Cross-Entropy (BCE / Log-Loss) + L2 regularization.** Each per-moment log-loss term is identically equal to the classic probability form:

$$
\ell(z_{s,m}, y_s) = \ln\big(1 + e^{z_{s,m}}\big) - y_s z_{s,m} \;\equiv\; -\Big[y_s \ln p_{s,m} + (1 - y_s)\ln\big(1 - p_{s,m}\big)\Big]
$$

Positive (`DONE`) and negative (`NOT_DONE`) labels are **strictly symmetric** in the loss — Habitus deliberately avoids asymmetric false-positive weights or focal loss so interruption penalties are not mixed into occurrence-propensity estimation, leaving interruption control to the independent gate layer (Section 4). Defaults are $\lambda = 4.0$ (`l2`) and $\lambda_b = 0.25$ (`bias_l2`). Because both bias and feature weights carry strictly positive L2 penalties, $J(b, w)$ is strictly convex with a unique global minimizer. **Note: tail survival is outside the training objective (estimated in closed form and added as $+\beta \ln R$ at inference), and default `learn_reminded = true` includes reminded completions in logistic training, so the final output $P$ is a time-adjusted probability estimate rather than a mathematically guaranteed calibrated natural probability; gate penalties never backpropagate gradients into $(b, w)$.**

**Analytical gradient derivation and coordinate Newton updates (not multi-layer backprop or online SGD):**
Because $z_i = b + \sum_j w_j x_{i,j}$ is a single-layer linear model (no hidden layers), Habitus does not build a neural backpropagation graph or perform online SGD / Adam steps. Instead, each night it solves from scratch using closed-form first and second derivatives via pure-stdlib **Cyclic Coordinate Descent (CCD)**. For sample row $i$ with binary indicator $x_{i,j} \in \{0, 1\}$, the chain rule gives:

$$
\frac{\partial \ell_i}{\partial z_i} = p_i - y_i, \qquad \frac{\partial^2 \ell_i}{\partial z_i^2} = p_i(1 - p_i), \qquad \frac{\partial z_i}{\partial b} = 1, \quad \frac{\partial z_i}{\partial w_j} = x_{i,j}
$$

Summing weighted derivatives over the active rows $I_j = \{i : x_{i,j} = 1\}$ (all rows for bias $b$) and adding the L2 derivatives ($\lambda_j \theta_j$ and $\lambda_j$) constructs a safeguarded, step-clipped coordinate Newton update per coordinate:

1. **Deterministic initialization:** Features are indexed in canonical lexicographical order; state starts at $b = 0, w = 0, z_i = 0$ so results are independent of input order.
2. **Coordinate gradient, safeguarded curvature, and step update:** Each sweep updates bias $b$ first, then each feature $j$ over its active rows $I_j$:

   $$
   p_i = \sigma(z_i), \qquad g_j = \frac{\partial J}{\partial \theta_j} = \lambda_j \theta_j + \sum_{i \in I_j} q_i (p_i - y_i)
   $$

   $$
   H_j = \lambda_j + 10^{-6} + \sum_{i \in I_j} q_i \max\big(p_i(1 - p_i),\; 10^{-4}\big)
   $$

   $$
   \Delta_j = \operatorname{clip}\!\left(-\frac{g_j}{H_j},\; -2.0,\; 2.0\right)
   $$

   The curvature floor $10^{-4}$ and Hessian guard $10^{-6}$ prevent near-zero second derivatives in saturated sigmoid tails from destabilizing steps, while clipping $\Delta_j \in [-2.0, 2.0]$ bounds extreme moves (a damped, clipped coordinate Newton approximation rather than an exact line search). Whenever $|\Delta_j| > 10^{-7}$, both the parameter and the cached linear scores update **immediately in place** (Gauss-Seidel style):

   $$
   \theta_j \leftarrow \theta_j + \Delta_j, \qquad z_i \leftarrow z_i + \Delta_j \quad (\forall i \in I_j)
   $$

   So coordinate $j+1$ immediately sees refreshed probabilities $p_i = \sigma(z_i)$.
3. **Dual stopping criterion:** stops early only when both $\max_j |\Delta_j| < 10^{-4}$ and $\|\nabla J(b, w)\|_\infty < 10^{-4}$; otherwise runs up to `ccd_sweeps = 30` sweeps (under highly collinear features or tiny regularization, it stops at the sweep cap).

### 3.3 Six-Bucket Empirical Bayes Tail-Survival Curves

Logistic regression captures whether today's context favors behavior $w$, while remaining opportunity shrinks as the day passes. Habitus models time-of-day decay with **Empirical Bayes tail-survival curves** (`habitus/scene/weights/progress.py`, `training.py`):

1. **Equal-width local-offset buckets:** Default $B = 6$ four-hour buckets (`00–04`, `04–08`, `08–12`, `12–16`, `16–20`, `20–24`), computed via integer microseconds elapsed since local midnight using each timestamp's own offset:

   $$
   k(t) = \operatorname{clip}\!\left(\left\lfloor \frac{\text{elapsed}_{\mu s}(t) \cdot B}{86\,400\,000\,000} \right\rfloor,\; 0,\; B - 1\right)
   $$

2. **Natural-only counts and independent decay clock:** For each word, Segment 1 ($g = 1$) and Segment 2+ ($g = 2+$) are estimated separately. Only **non-reminded** (`not segment.reminded`) `DONE / NOT_DONE` segments advance each group's active-day decay clock, and only the natural completion set $\mathcal{S}_{w,g}^{\text{nat}} = \{s \in (w, g) : y_s = \text{DONE},\; \neg\text{reminded}_s\}$ adds mass at each segment's `ended_at` bucket:

   $$
   c_{w,g,k} = \sum_{s \in \mathcal{S}_{w,g}^{\text{nat}}} a_s^{\text{nat}} \cdot \mathbf{1}[k(e_s) = k]
   $$

   Excluding **reminded segments themselves** (`not segment.reminded`) ensures that reminded Segment-1 completions neither add counts nor advance Segment 1's active-day decay clock, so long stretches of reminded Segment-1 completions do not decay away Segment 1's natural timing distribution, and both curves remain strictly invariant to `learn_reminded`. (Note: any subsequent non-reminded unfinished segment (`NOT_DONE`) that follows a reminded Segment-1 completion belongs to Segment 2+ and still advances the repeat-segment decay clock normally.)
3. **Shared user prior $\pi_{\text{user}}$:** Across all words $V$ in the lane with non-zero natural Segment-1 counts, normalize each word's Segment-1 PMF, average **equally per word** (preventing high-frequency words from dominating), and apply Dirichlet smoothing ($\varepsilon = 0.05$):

   $$
   \bar{p}_k = \frac{1}{|V|} \sum_{w \in V} \frac{c_{w,1,k}}{\sum_{j=0}^{B-1} c_{w,1,j}}, \qquad \pi_{\text{user},k} = \frac{\bar{p}_k + \varepsilon}{1 + B \varepsilon}
   $$

   If $V$ is empty, $\pi_{\text{user}}$ falls back to uniform $1/B$.
4. **Per-word shrinkage and tail survival:** Shrink toward $\pi_{\text{user}}$ with prior strength $\alpha = 5.0$, then accumulate right-to-left with floor $10^{-8}$:

   $$
   \widehat{p}_{w,g,k} = \frac{c_{w,g,k} + \alpha\,\pi_{\text{user},k}}{\sum_{j=0}^{B-1} c_{w,g,j} + \alpha}, \qquad R_{w,g}(k) = \operatorname{clip}\!\left(\sum_{j=k}^{B-1} \widehat{p}_{w,g,j},\; 10^{-8},\; 1.0\right)
   $$

   Stored as `survival` (Segment 1) and `survival_repeat` (Segment 2+), always starting at $R_{w,g}(0) = 1.0$.

### 3.4 Inference Formula and Live Clock Advancement

At inference time, for word $w$, segment number $s$, cumulative signals $X_s(t)$, and timestamp $t$ (`habitus/scene/weights/model.py`):

$$
P_{w,s}(t) = \sigma\!\left(b_w + \sum_{f \in X_s(t)} w_{w,f} + \beta \ln R_{w, g(s)}\big(k(t)\big)\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \beta = 0.6
$$

Equivalently, tail survival scales **odds** (not raw probability):

$$
\frac{P_{w,s}(t)}{1 - P_{w,s}(t)} = \exp\!\left(b_w + \sum_{f \in X_s(t)} w_{w,f}\right) \cdot \Big[R_{w, g(s)}\big(k(t)\big)\Big]^{\beta}
$$

Because $0 < R \le 1$, $\ln R \le 0$ smoothly suppresses stale late-day alerts once the typical window has passed.

**Clock advancement and DST safety:**
- Training (`advance_progress = False`) never injects clock-only moments.
- Daytime/nightly reading (`advance_progress = True`) injects a clock-only moment (`new = ()`) only when a non-target completion advances strictly into a later bucket.
- Live evaluation (`DaytimeGate._judge`) advances evaluation time from `last.at` to `local_seen` only when `survival_beta > 0`, `local_seen.date() == seen.day`, `local_seen_utc > last.at_utc`, and `bucket(local_seen) > bucket(last.at)` (keeping `formed_at = last.at`), preventing DST fall-back from reviving expired opportunities.

---

## 4. Reminder Gate and Nightly Settlement (`habitus.scene.gate/v2`)

A high score alone does not trigger a reminder. Daytime evaluation reads the latest gate table from strictly before today, and nightly settlement computes tonight's updated table for tomorrow.

### 4.1 Calibrated Baseline and Dynamic Threshold Adjustment (`0.70–0.95`)

`scene.gate.target` selects one of three discrete tiers mapped to a calibrated baseline $L = \operatorname{round}(0.90 - \text{target}, 10)$:

| `scene.gate.target` | Baseline `line` ($L$) | Effective range (to `ceiling = 0.95`) | Profile |
|---:|---:|---:|---|
| `0.15` | `0.75` | `0.75 – 0.95` | More conservative, fewer interruptions |
| `0.20` (default) | `0.70` | `0.70 – 0.95` | Balanced default |
| `0.25` | `0.65` | `0.65 – 0.95` | More proactive |

> Note: `target` is a calibrated mapping parameter, not an online feedback controller that guarantees empirical false-positive rate equals `target`.

Each word holds independent state `WordGate(offset=0.0, muted_until=None)`, giving effective threshold:

$$
T_w = \min\!\big(\text{ceiling},\; \operatorname{round}(L + \text{offset}_w,\; 10)\big)
$$

**Gate adjustment is a nightly discrete rule-based state machine, not gradient descent** (daytime only reads last night's table; updates take effect the next day). Under default parameters (`L = 0.70`, `ceiling = 0.95`, `offset_step = 0.08`, `offset_cap = 0.30`), $T_w$ moves across **`0.70` to `0.95`** as follows:

| Direction | Trigger summary (full rules in Section 4.3) | `offset` update | Trajectory under default `L = 0.70` |
|---|---|---|---|
| **Step up (stricter)** | Valid explicit negative ("Not this time", also starts 7-day cooldown); or spoken positive-width `NOT_DONE` (with `natural_count >= 5`, not masked by "Already done") | $\min(0.30,\; \text{offset} + 0.08)$ | `offset`: `0.00 → 0.08 → 0.16 → 0.24 → 0.30`<br/>$T_w$: **`0.70 → 0.78 → 0.86 → 0.94 → 0.95`** (`0.70 + 0.30 = 1.00` clips at `ceiling = 0.95`) |
| **Step down (recover)** | Spoken `DONE` settled as `RIGHT`; or **unsaid natural `DONE`** (only for leftover `offset > 0` from last night with zero same-day penalties), both requiring not muted, `natural_count >= 5`, and pre-action reach of baseline $L = 0.70$ (one step **per eligible segment**) | $\max(0.00,\; \text{offset} - 0.08)$ | From uncapped `0.24`: $T_w$ steps `0.94 → 0.86 → 0.78 → 0.70`<br/>From capped `0.30`: `offset` steps `0.30 → 0.22 → 0.14 → 0.06 → 0.00`, giving $T_w$: **`0.95 → 0.92 → 0.84 → 0.76 → 0.70`** |
| **Unchanged** | `said_after_start` collision, "Already done", `UNKNOWN` without a valid explicit rejection, or non-rejection `NOT_DONE` below `min_occurrences` / `DONE` missing recovery conditions | Unchanged | Keeps current `offset` and $T_w$ |

> Note: Neutral feedback `"Noted"` (polarity `中`) is non-closing and ignored by settlement — it **does not lock `offset` unchanged**; the segment still settles by its actual behavior outcome (`DONE` can step down, `NOT_DONE` can step up).

Crucially, even if repeated false positives push a word up to `0.95` (suppressing daytime alerts), unsaid natural completions that cross the **baseline $L = 0.70$** before action start still step `offset` down by `0.08` per eligible segment — allowing elevated thresholds to self-heal rather than getting permanently stuck.

### 4.2 Daytime Evaluation Pipeline and Active-Task Protection

After every normally recorded turn, `DaytimeGate.recorded()` runs a serialized pass (`habitus/runtime/daytime_gate.py`):

1. **Continuation active spans:** If the turn picked the lane's continuation token pointing to a valid word, record a short-lived span in `_active_spans.json` (max 256 words, clamping $\le 60$ s positive clock skew to `seen_utc`). Used strictly for `doing_now`, never for segmentation or training.
2. **Load snapshots:** Latest readable weight table (`table.through < day`) and latest gate table strictly before `day` (or `starting_table`).
3. **Merge events:** Combine unsealed judgements and tree records for yesterday and today (deduplicated by `chain_digest`), keep events completed by `seen_utc + 60s`, and score each open segment.
4. **Pre-filter and `doing_now`:**
   - Skip if live confidence is below $T_w$;
   - Skip if `doing_now` is true — any event or active continuation span for $w$ (or its children) satisfies $\text{started\_at} \le \text{now}$ and $\text{now} - \text{last\_seen} \le 900\text{ s}$ (`foresight.doing_now_minutes = 15`) in UTC.
5. **Four-stage gate (`judge_open_segment`):** Evaluated strictly in order **1 → 2 → 4 → 3**:

| Order | Stage | Condition (default) | Failure verdict |
|---|---|---|---|
| Stage 1 | Natural history floor | `natural_count >= min_occurrences` (5) | `TOO_FEW` |
| Stage 2 | Effective threshold | `confidence >= T_w` | `BELOW_LINE` |
| Stage 4 | Daily cap | Word's `said` count today `< daily_limit` (1) | `DAILY_LIMIT` |
| Stage 3 | Rejection cooldown | Not `day <= muted_until` | `SILENT` |
| Pass all | Eligible | — | `SAY` |

6. **Log & publish:** The first passing pre-filter for `(word, segment_number)` appends to `habitus.daytime_gate/v2`. Live-vocabulary words with verdict `SAY` not already in today's `said` log for the current segment are published via `ReminderOutlet.publish_opportunities()` (late turns from yesterday never overwrite today's outlet).

### 4.3 Nightly Settlement, Soft Offset, and Independent Cooldown

During nightly generation, `settle_gate_day()` runs in three phases (`habitus/scene/weights/gate.py`):

1. **Full-day penalty pre-scan (`prescan_penalties`):** Scans all valid penalties across the day (valid explicit negative feedback on placed, zero-width, or unplaced reminders, plus eligible `SAID` `NOT_DONE` segments without collision) into `penalized_today`, guaranteeing that **unsaid natural completions never cancel a same-day penalty**.
2. **Per-segment accounting:** Classifies each segment into one of 7 `Bucket` values (`never_open`, `said`, `too_few`, `below_line`, `daily_limit`, `silent`, `not_taken`). For positive-width `SAID` segments:

| Condition (priority order) | Result | `offset` update | `muted_until` update |
|---|---|---|---|
| `answer == DONE` and `said_after_start` collision | `UNCOUNTED` | Unchanged | Unchanged |
| Valid explicit negative ("Not this time") | `WRONG` | $\min(\text{cap}, \text{offset} + 0.08)$ | $\max(\text{existing}, d + 7)$ if `reject_cooldown_days > 0` |
| Valid explicit "Already done" | `UNCOUNTED` | Unchanged | Unchanged |
| `answer == UNKNOWN` | `UNCOUNTED` | Unchanged | Unchanged |
| `answer == DONE` | `RIGHT` | $\max(0, \text{offset} - 0.08)$ if recovery conditions hold | Unchanged |
| `answer == NOT_DONE` | `WRONG` | Raise one step if `natural_count >= min_occurrences` | Unchanged |

- **Recovery conditions (for `RIGHT`):** `natural_count >= min_occurrences`, not muted on `day`, and the segment reached the **baseline** $L$ strictly before the behavior started ($t_{\text{base\_hit}} < \text{ended\_at}$). Note: an explicit positive ("Do it now") does not override behavior outcome.
- **Unsaid natural recovery:** If a word has leftover `offset > 0`, is not in `penalized_today`, meets `min_occurrences`, is not muted, completes naturally (`DONE`), and reached baseline $L$ before action start, `offset` also steps down by `0.08`. Elevated thresholds can therefore self-recover over time.
- **Independent negative cooldown:** Muting checks inclusive `day <= muted_until` (e.g., rejecting on March 2 with 7-day cooldown mutes March 3–9 and resumes March 10). Natural completions never shorten cooldown.
- **Multi-reminder ordering boundary:** Under default `daily_limit = 1`, at most one reminder is active per word per day. If configured for multiple reminders per day, a spoken `RIGHT` can still lower offset and boundary clamping at $[0, \text{offset\_cap}]$ makes final offset order-dependent (while `muted_until` remains order-invariant).

3. **Deferred unplaced rejections & cleanup:** Applies valid explicit negative feedback from zero-width or unplaced reminders, clamps offsets to `offset_cap`, and clears expired `muted_until <= settle_day`.

### 4.4 Two-Day Feedback Replay and Daytime Reconciliation

- **2-day replay, predecessor digest, and durable replay checkpoint (`FEEDBACK_REPLAY_DAYS = 2`, `habitus/runtime/generation_gate.py`):** Because late transcripts can arrive during the 24-hour retention window after yesterday already settled, nightly generation checks settled days in `[yesterday - 2, first)` (where `first` is the first unsettled day, normally `yesterday`) by computing canonical SHA-256 `said_digest` (word, `reached_at`, `claimed_at`, and closing feedback polarity/source/UTC timestamp; ignoring non-closing "Noted" and gate hyperparameters). Each newly written `GateDay` also records the canonical SHA-256 `previous_digest` of its predecessor gate table (while remaining backward-compatible when reading older `v2` records without that field). During active replays or in-window probe I/O failures, an atomic checkpoint `.replay.json` (`habitus.scene.gate_replay/v1`) persists the replay cursor and predecessor table snapshots until the chain resolves, and weight/gate pruning protects required snapshots for up to 30 days (`MAX_PENDING_REPLAY_DAYS`). Whenever an intermediate day is skipped (due to transient I/O failure or missing weight snapshots) and its successor settles from a conservatively merged table, that successor `GateDay` records the exact `carried_input` table alongside the skipped on-disk predecessor's `bypassed_digest`; even if an intermediate weight snapshot is permanently gone (clearing the checkpoint so pruning does not leak indefinitely) or `.replay.json` itself is corrupted externally, the run reports the failure and uses `carried_input`/`bypassed_digest` to prevent stale on-disk predecessors from overwriting already-merged days or erasing active cooldowns.
- **Daytime reconciliation (`habitus/scene/weights/daytime.py`):** Maps each daytime log entry by `seen_at` onto nightly segments to track `landed_reached`, `landed_not_reached`, `no_segment`, `extra_same_segment`, `later`, `missed`, and `other_table`/`other_gate` for observability without replacing nightly ground truth.

---

## 5. Delivery Outlet, Transcript Evidence, and Attribution

### 5.1 Fixed Four Options and Polarity Mapping

All six hosts share the same four fixed choices (`habitus/pre/conversation/question_evidence.py`):

| Option shown to user | Polarity | Closes reminder feedback? | Effect on gate & training |
|---|---|---|---|
| `现在就做` (Do it now) | `正` (positive) | Yes | Does not force `RIGHT`; still settled by actual behavior |
| `这次不用` (Not this time) | `负` (negative) | Yes | Marks `WRONG`, raises `offset +0.08`, starts 7-day cooldown; excluded from reminded attribution |
| `知道了` (Noted) | `中` (neutral) | No | Non-closing; ignored by settlement; displayed reminder is still not re-claimed |
| `已经做过了` (Already done) | `已做` (already done) | Yes | Gate marks `UNCOUNTED` (no penalty); training masks segment to `UNKNOWN`; excluded from reminded attribution |

### 5.2 Opportunity Anchoring, 3-Tier Claim Priority, and Leases

- **Segment-anchored identity:** Opportunities group by `(lane, day, kind_token)` with `deadline` at the next local midnight. Same-segment opportunities (`formed_at >= segment_started_at`) preserve stable request IDs (`<lane>.<YYYYMMDD>.<kind_token>.r<seq>`) and initial frozen confidence when uniquely open or actively leased.
- **3-tier claim priority (`POST /api/v1/reminders/claim`):**
  1. **Tier 1:** Fresh, never-claimed requests;
  2. **Tier 2:** Previously claimed requests whose 30-minute lease expired without transcript proof of display;
  3. **Tier 3:** Backfill with the calling session's own active unasked leases if under `limit`.
  Within a tier, requests sort by `(deadline asc, frozen confidence desc, formed_at asc, stable day-hash)`. Leases use the local service clock: $\text{lease\_until} = \min(\text{now}_{\text{server}} + 30\text{ min},\; \text{deadline})$, capped at `foresight.outlet_claim_limit = 3`.
- **Catch-up deferral & quota accounting:** Claims defer while behavior analysis for that session is catching up. Daily quota counts persisted `said` lines, confirmed `asked` claims awaiting projection, and active unasked leases.

### 5.3 Transcript Evidence and Two-Step Commit

`claim()` records only the lease and `claimed` audit event — **never `said`**. When host transcripts arrive (`habitus/runtime/foresight_observe.py`):

1. **Bind question call:** Verifies host/session ownership (current or past holder), valid call window ($[\text{first\_claimed} - 2\text{ s},\; \max(\text{deadline}, \text{latest\_claimed}) + 30\text{ min}]$), at least 2 distinct fixed options, and unambiguous `request_id` or normalized-text match.
2. **Confirm display (`asked`):** Confirmed only by a successful tool result showing display (excluding `ERROR`/`CANCELLED` and rejected async calls) or a matching async reply. Two-step commit writes `feedback` audit events first (idempotent by `event_id`) and then projects a single `said` line (deduplicated by `request_id`).
3. **Timestamp note:** `SaidLine.reached_at` stores `formed_at`; for newly projected lines, `SaidLine.claimed_at` (legacy field name) actually stores the transcript-verified **`asked_at`**.
4. **24-hour retention & sweep:** Once `now >= deadline + 24h` (`RETENTION`), sweep appends `expired` for unasked claims and retires claim files once projections and staged responses have settled.

### 5.4 Explicit Feedback Arbitration (`resolve_feedback`)

When both fixed-option answers (`source = "option"`) and model-inferred free-text responses (`source = "model"`) exist for a reminder (`habitus/scene/weights/gate_model.py`):

1. Keep only closing polarities (`正`, `负`, `已做`), ignoring `中`;
2. If `behavior_done == DONE` and `ended_at` is set, discard responses with `at >= ended_at` (not applied for `NOT_DONE` / `UNKNOWN`);
3. Valid `option` responses strictly beat `model` responses;
4. Within the winning source tier, pick the earliest response in UTC.

### 5.5 Reminded Attribution and Isolation Matrix

Each night, `mark_reminded()` re-attributes `reminded` flags (`habitus/scene/weights/reminded.py`):

1. Place each `said` entry onto the latest segment opened at or before `reached_at`: $s^* = \max\{s : u_s \le \text{reached\_at}\}$ (at most one `said` per positive-width segment).
2. If that segment closed by a direct occurrence of $w$ (`closer.word == w`), with `claimed_at < closer.started_at` (otherwise `>=` is a `said_after_start` collision), and no valid `负` or `已做` feedback overrides it, mark the **first raw event** of that merged occurrence with `reminded = True`.

Exact isolation across learning channels:

| Event case | Increments `natural_count` / `first_natural` | Updates natural tail-survival & its decay clock | Trains logistic regression & `presence` |
|---|---|---|---|
| Natural direct completion | Yes | Yes | Yes |
| Reminded completion (`learn_reminded = true`, default) | **No** | **No** | Yes |
| Reminded completion (`learn_reminded = false`) | **No** | **No** | **No** (segment labeled `UNKNOWN`) |
| Direct completion after valid `负` | Yes (restored to natural) | Yes | Yes |
| Direct completion after valid `已做` | Yes | Segment masked | Segment masked (`excluded_segments`) |
| Child completion (for parent $w$) | **No** | **No** | **No** (segment labeled `UNKNOWN`) |

> Scope note: Under default `learn_reminded = true`, Habitus strictly isolates **natural occurrence counts, first natural date, and natural tail-survival curves and their decay clocks**. Reminded completions still contribute to logistic regression, `done_days`, `usual_per_day`, and relation-card `presence` counts. Setting `scene.weights.learn_reminded: false` excludes reminded segments from logistic regression and `presence` (labeling those segments `UNKNOWN`), while `done_days` and `usual_per_day` in `_record_day` still record the occurrence.

---

## 6. Worked Numerical Example: Thursday Weekly Report

Suppose by Wednesday night the weight table for `weekly_report` has learned:
- Bias $b = -1.20$;
- Feature weights: $w_{(\text{weekday}, \text{Thu})} = +1.85$, $w_{(\text{since}, \text{2–8d})} = +1.10$, $w_{(\text{day\_type}, \text{workday})} = +0.35$, $w_{(\text{today\_did}, \text{standup})} = +0.20$;
- Segment-1 natural 6-bucket tail-survival curve (mostly done on Thursday afternoons): $R_1 = [1.00,\; 0.98,\; 0.96,\; 0.85,\; 0.35,\; 0.04]$, with `natural_count = 8`;
- Wednesday's gate table has default state: $L = 0.70$, `offset = 0.00`, `muted_until = None`, so $T_w = 0.70$.

**Thursday 14:30 (Bucket 3: 12:00–16:00)** right after a `standup` turn:
1. Linear logit: $z_{\text{lin}} = -1.20 + 1.85 + 1.10 + 0.35 + 0.20 = +2.30$;
2. Tail-survival term ($R_1(3) = 0.85,\; \beta = 0.6$): $0.6 \ln(0.85) \approx -0.0975$;
3. Confidence: $P = \sigma(2.30 - 0.0975) = \sigma(2.2025) \approx 0.900$;
4. Gate check: not `doing_now`, `8 >= 5`, `0.900 >= 0.70`, `0 < 1` today, not muted → `SAY`, published to the outlet.

**If unasked until 21:00 (Bucket 5: 20:00–24:00) and a new turn triggers daytime re-evaluation at 21:00:**
- Tail-survival term drops to $0.6 \ln(0.04) \approx -1.931$;
- Confidence falls to $P = \sigma(2.30 - 1.931) = \sigma(0.369) \approx 0.591 < 0.70$ → stays silent and clears any previously published open opportunity for that segment (note: if 14:30 published an opportunity and no subsequent turn triggers re-evaluation before 21:00, claiming from the outlet does not rescore on its own).

**Friday nightly settlement:**
- If asked at 14:35 and you choose "Do it now" and complete the report at 15:10: settled as `RIGHT` (and attributed `reminded = True`, keeping natural count and tail survival untouched).
- If you choose "Not this time": settled as `WRONG`, `offset` rises from `0.00` to `0.08` (threshold `0.78`), and `muted_until = Thu + 7 days`. After cooldown expires, future natural completions that crossed baseline `0.70` prior to starting smoothly step `offset` back toward `0.00`.

---

## 7. Configuration Reference and Verification Map

### 7.1 Default Hyperparameters

| Config path | Default | Purpose | Definition |
|---|---|---|---|
| `behavior.unwatched_tolerance_seconds` | `1800.0` | Session unobserved gap tolerance (seconds, strict `>`) | `habitus/config/behavior.py` |
| `temporal.merge_window_minutes` | `45` | Adjacent-start merge window (minutes, `2700` s) | `habitus/config/temporal.py` |
| `scene.weights.l2` / `bias_l2` | `4.0` / `0.25` | Feature and bias L2 regularization | `habitus/config/scene.py` |
| `scene.weights.decay_gamma` | `0.93` | Active-day exponential decay $\gamma$ | `habitus/config/scene.py` |
| `scene.weights.ccd_sweeps` | `30` | Maximum CCD sweeps | `habitus/config/scene.py` |
| `scene.weights.gap_bands` | `[1, 8, 17, 33]` | Upper day bounds for recency buckets | `habitus/config/scene.py` |
| `scene.weights.survival_buckets` | `6` | Equal-width time-of-day buckets $B$ | `habitus/config/scene.py` |
| `scene.weights.survival_beta` | `0.6` | Log tail-survival multiplier $\beta$ | `habitus/config/scene.py` |
| `scene.weights.survival_prior_strength` | `5.0` | Empirical Bayes prior strength $\alpha$ | `habitus/config/scene.py` |
| `scene.weights.survival_dirichlet_eps` | `0.05` | User prior Dirichlet smoothing $\varepsilon$ | `habitus/config/scene.py` |
| `scene.weights.learn_reminded` | `true` | Whether logistic regression & `presence` learn reminded segments | `habitus/config/scene.py` |
| `scene.gate.min_occurrences` | `5` | Stage-1 natural occurrence floor | `habitus/config/scene.py` |
| `scene.gate.target` | `0.20` | Target tier (`0.15` / `0.20` / `0.25`) | `habitus/config/scene.py` |
| `scene.gate.ceiling` | `0.95` | Maximum per-word effective threshold | `habitus/config/scene.py` |
| `scene.gate.offset_step` / `offset_cap` | `0.08` / `0.30` | Soft-offset step and upper cap | `habitus/config/scene.py` |
| `scene.gate.reject_cooldown_days` | `7` | Independent cooldown days after explicit rejection | `habitus/config/scene.py` |
| `scene.gate.daily_limit` | `1` | Per-word daily reminder cap (`null` = unlimited) | `habitus/config/scene.py` |
| `foresight.doing_now_minutes` | `15.0` | Active-task & continuation suppression window (minutes) | `habitus/config/foresight.py` |
| `foresight.outlet_lease_minutes` | `30.0` | Claim lease duration (minutes) | `habitus/config/foresight.py` |
| `foresight.outlet_claim_limit` | `3` | Maximum reminders returned per claim (1–20) | `habitus/config/foresight.py` |

### 7.2 Verification Test Map

| Verification area | Test suite |
|---|---|
| CCD KKT residuals & independent Newton reference | `tests/unit/scene/test_weights_update.py`, `test_weights_reference.py` |
| 6-bucket tail survival & Segment-1 reminded non-pollution | `tests/unit/scene/test_weights_day_progress.py` |
| Causal segmentation, first-day truncation, hierarchy & gaps | `tests/unit/scene/test_weights_rules.py` |
| 4-stage gate, penalty isolation, cooldown & reference parity | `tests/unit/scene/test_weights_gate.py`, `test_weights_gate_reference.py` |
| 72-night prediction + gate end-to-end seam | `tests/unit/scene/test_weights_gate_seam.py` (CI `full-seam` job) |
| 2-day feedback replay, reconciliation, skew & DST | `tests/unit/runtime/test_generation_gate.py`, `test_daytime_gate.py` |
| 3-tier claiming, transcript evidence & runtime loop | `tests/unit/runtime/test_foresight_outlet.py`, `tests/integration/test_said_day.py` |
