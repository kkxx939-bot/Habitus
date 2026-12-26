// pi 没有内置"停下来问人、给选项、等作答"的工具（它的 README 说跳过了这类功能）。
// Phase 2A 升级（含对抗审查加固）：
// 1. 支持可选 id（提醒 request_id），按 sessionId 隔离的 pendingReminders 存储每轮替换并维护并发 inFlight 预占；
// 2. 弹窗前确定性护栏（Pre-UI Validator）：校验所有题目的 options 非空且含有效 label；
//    对带 id 或含 >=2 个固定选项的提问，要求精确原始 id（不宽容前后空白）命中本轮未占用的待办提醒、
//    4 固定选项精确一字不差、题文不重复；不合格在弹窗前直接抛错，绝不弹破损 UI；
// 3. UI 显示服务端可信 kind 徽标与 `label — description`，用 Map<display, rawLabel> 无损还原原 label；
// 4. 多题中途按 Esc（k > 0）：发射无歧义的结构化 JSON（format: "pi_ask_user_v1"），明确每题 answered/dismissed/not_shown
//    及 custom 标志，彻底消除自由输入引号歧义或字面输入 "[NOT_SHOWN]" 误判。

export const QUESTION_TOOL = "ask_user";
export const FIXED_REMINDER_OPTIONS = Object.freeze(["现在就做", "这次不用", "知道了", "已经做过了"]);
const OTHER = "自己填…";
const PI_STRUCTURED_FORMAT = "pi_ask_user_v1";
const MAX_SESSIONS = 64;
const MAX_PER_SESSION = 32;

const PARAMETERS = {
  type: "object",
  properties: {
    questions: {
      type: "array",
      minItems: 1,
      maxItems: 4,
      items: {
        type: "object",
        properties: {
          id: {
            type: "string",
            description: "Reminder request_id copied verbatim from the Habitus reminder block (omit for non-reminder questions)",
          },
          question: { type: "string", description: "The question to show the user, complete and self-contained" },
          options: {
            type: "array",
            minItems: 1,
            items: {
              type: "object",
              properties: {
                label: { type: "string", description: "Short option label" },
                description: { type: "string" },
              },
              required: ["label"],
            },
          },
        },
        required: ["question", "options"],
      },
    },
  },
  required: ["questions"],
};

export function createPendingReminderStore({ now = () => Date.now() } = {}) {
  const bySession = new Map();
  const inFlightBySession = new Map();

  function pruneSession(map) {
    const current = now();
    for (const [id, entry] of map.entries()) {
      if (entry.deadlineMs != null && entry.deadlineMs <= current) map.delete(id);
    }
    while (map.size > MAX_PER_SESSION) {
      const oldest = map.keys().next().value;
      if (oldest == null) break;
      map.delete(oldest);
    }
  }

  function insertReminders(map, reminders) {
    for (const item of reminders) {
      if (!item || typeof item.request_id !== "string" || !item.request_id.trim()) continue;
      const id = item.request_id.trim();
      const parsedDeadline = typeof item.deadline === "string" ? Date.parse(item.deadline) : NaN;
      const options = Array.isArray(item.options) && item.options.length > 0
        ? item.options.map((opt) => String(opt).trim()).filter(Boolean)
        : [...FIXED_REMINDER_OPTIONS];
      map.delete(id);
      map.set(id, {
        request_id: id,
        kind: typeof item.kind === "string" && item.kind.trim() ? item.kind.trim() : String(item.text || "").trim(),
        text: String(item.text || "").trim(),
        options,
        deadlineMs: Number.isFinite(parsedDeadline) ? parsedDeadline : null,
      });
    }
    pruneSession(map);
  }

  function ensureSession(sessionId) {
    let map = bySession.get(sessionId);
    if (!map) {
      while (bySession.size >= MAX_SESSIONS) {
        const oldest = bySession.keys().next().value;
        if (oldest == null) break;
        bySession.delete(oldest);
        inFlightBySession.delete(oldest);
      }
      map = new Map();
      bySession.set(sessionId, map);
    }
    return map;
  }

  return {
    replace(sessionId, reminders) {
      if (typeof sessionId !== "string" || !sessionId) return;
      inFlightBySession.delete(sessionId);
      if (!Array.isArray(reminders) || reminders.length === 0) {
        bySession.delete(sessionId);
        return;
      }
      const map = ensureSession(sessionId);
      map.clear();
      insertReminders(map, reminders);
      if (map.size === 0) bySession.delete(sessionId);
    },

    record(sessionId, reminders) {
      if (typeof sessionId !== "string" || !sessionId || !Array.isArray(reminders) || reminders.length === 0) return;
      const map = ensureSession(sessionId);
      insertReminders(map, reminders);
      if (map.size === 0) bySession.delete(sessionId);
    },

    forSession(sessionId) {
      if (typeof sessionId !== "string" || !sessionId) return new Map();
      const map = bySession.get(sessionId);
      if (!map) return new Map();
      pruneSession(map);
      if (map.size === 0) bySession.delete(sessionId);
      return map;
    },

    inFlight(sessionId) {
      if (typeof sessionId !== "string" || !sessionId) return new Set();
      return inFlightBySession.get(sessionId) || new Set();
    },

    reserve(sessionId, ids) {
      if (typeof sessionId !== "string" || !sessionId || !ids || ids.length === 0) return;
      let set = inFlightBySession.get(sessionId);
      if (!set) {
        set = new Set();
        inFlightBySession.set(sessionId, set);
      }
      for (const id of ids) set.add(id);
    },

    release(sessionId, ids) {
      if (typeof sessionId !== "string" || !sessionId || !ids || ids.length === 0) return;
      const set = inFlightBySession.get(sessionId);
      if (!set) return;
      for (const id of ids) set.delete(id);
      if (set.size === 0) inFlightBySession.delete(sessionId);
    },

    consume(sessionId, requestId) {
      if (typeof sessionId !== "string" || !sessionId || typeof requestId !== "string" || !requestId) return;
      const map = bySession.get(sessionId);
      if (map) {
        map.delete(requestId);
        if (map.size === 0) bySession.delete(sessionId);
      }
      const set = inFlightBySession.get(sessionId);
      if (set) {
        set.delete(requestId);
        if (set.size === 0) inFlightBySession.delete(sessionId);
      }
    },
  };
}

function fixedOptionHits(options) {
  const fixed = new Set(FIXED_REMINDER_OPTIONS);
  const seen = new Set();
  for (const option of options || []) {
    const label = typeof option?.label === "string" ? option.label.trim() : "";
    if (fixed.has(label)) seen.add(label);
  }
  return seen.size;
}

function sameExactLabels(actual, expected) {
  return actual.length === expected.length && actual.every((value, idx) => value === expected[idx]);
}

function validateBeforeUI(questions, sessionPending, sessionInFlight, enforceFixedOptions) {
  if (!Array.isArray(questions) || questions.length === 0) {
    throw new Error("Invalid ask_user payload: questions must be a non-empty array");
  }
  const seenIds = new Set();
  const seenTexts = new Set();
  const matchedMeta = new Map();
  const errors = [];

  for (let i = 0; i < questions.length; i += 1) {
    const item = questions[i];
    const text = typeof item?.question === "string" ? item.question.trim() : "";
    if (!text) errors.push(`questions[${i}].question must be non-empty`);
    else if (seenTexts.has(text)) errors.push(`questions[${i}].question duplicates an earlier question in the same call`);
    else seenTexts.add(text);

    if (!Array.isArray(item?.options) || item.options.length === 0) {
      errors.push(`questions[${i}].options must be a non-empty array`);
      continue;
    }
    const invalidOption = item.options.some((opt) => typeof opt?.label !== "string" || !opt.label.trim());
    if (invalidOption) {
      errors.push(`questions[${i}].options must contain non-empty string labels`);
      continue;
    }

    const hasExplicitId = item?.id !== undefined;
    const looksLikeReminder = hasExplicitId || (enforceFixedOptions && fixedOptionHits(item.options) >= 2);
    if (!looksLikeReminder) continue;

    if (typeof item?.id !== "string" || !item.id || item.id !== item.id.trim()) {
      errors.push(`questions[${i}] looks like a Habitus reminder but is missing an exact 'id' (copy request_id verbatim without surrounding spaces)`);
      continue;
    }
    const rawId = item.id;
    if (seenIds.has(rawId)) {
      errors.push(`questions[${i}].id="${rawId}" is duplicated within this ask_user call`);
      continue;
    }
    seenIds.add(rawId);
    if (sessionInFlight.has(rawId)) {
      errors.push(`questions[${i}].id="${rawId}" is already in flight in another ask_user call`);
      continue;
    }
    const meta = sessionPending.get(rawId);
    if (!meta) {
      errors.push(`questions[${i}].id="${rawId}" is not an active claimed reminder in this session`);
      continue;
    }
    const actualRawLabels = item.options.map((opt) => opt.label);
    if (!sameExactLabels(actualRawLabels, meta.options)) {
      errors.push(`questions[${i}] options must exactly match [${meta.options.join(", ")}]`);
      continue;
    }
    matchedMeta.set(i, meta);
  }
  if (errors.length > 0) {
    throw new Error(`Invalid ask_user reminder payload (fix and retry silently): ${errors.join("; ")}`);
  }
  return matchedMeta;
}

export function questionTool({ pendingReminders, resolveSessionId } = {}) {
  return {
    name: QUESTION_TOOL,
    label: "Ask user",
    description: "Stop and ask the user one or more multiple-choice questions, then wait for the answers. "
      + "Use it when you need the user's decision; the user may also type a free answer.",
    parameters: PARAMETERS,
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      if (!ctx?.hasUI || typeof ctx.ui?.select !== "function") {
        throw new Error("No interactive UI to ask the user in this mode");
      }
      const sessionId = typeof resolveSessionId === "function"
        ? (resolveSessionId(ctx) || "")
        : (ctx?.sessionManager?.getSessionId?.() || "");
      const enforceFixedOptions = Boolean(pendingReminders);
      const sessionPending = pendingReminders ? pendingReminders.forSession(sessionId) : new Map();
      const sessionInFlight = pendingReminders ? pendingReminders.inFlight(sessionId) : new Set();
      const questions = Array.isArray(params?.questions) ? params.questions : [];
      const matchedMeta = validateBeforeUI(questions, sessionPending, sessionInFlight, enforceFixedOptions);
      const reservedIds = Array.from(matchedMeta.values(), (meta) => meta.request_id);
      if (pendingReminders && reservedIds.length > 0) pendingReminders.reserve(sessionId, reservedIds);

      const answers = [];
      const customFlags = [];
      let dismissedAt = -1;
      try {
        for (let i = 0; i < questions.length; i += 1) {
          const item = questions[i];
          const meta = matchedMeta.get(i);
          const promptTitle = meta?.kind ? `[提醒·${meta.kind}] ${item.question}` : item.question;
          const displayToLabel = new Map();
          const choices = [];
          for (const option of item.options) {
            const rawLabel = option.label;
            const desc = typeof option.description === "string" ? option.description.trim() : "";
            const display = desc ? `${rawLabel} — ${desc}` : rawLabel;
            displayToLabel.set(display, rawLabel);
            choices.push(display);
          }
          let chosen;
          let isCustom = false;
          try {
            chosen = await ctx.ui.select(promptTitle, [...choices, OTHER]);
            if (chosen === OTHER) {
              isCustom = true;
              chosen = await ctx.ui.input(promptTitle, "");
            } else if (chosen != null && displayToLabel.has(chosen)) {
              chosen = displayToLabel.get(chosen);
            }
          } catch (error) {
            if (meta && pendingReminders) pendingReminders.consume(sessionId, meta.request_id);
            throw error;
          }
          if (chosen == null || String(chosen).trim() === "") {
            if (meta && pendingReminders) pendingReminders.consume(sessionId, meta.request_id);
            if (i === 0) throw new Error("The user dismissed this question");
            dismissedAt = i;
            break;
          }
          answers.push(String(chosen).trim());
          customFlags.push(isCustom);
          if (meta && pendingReminders) pendingReminders.consume(sessionId, meta.request_id);
        }
      } finally {
        if (pendingReminders && reservedIds.length > 0) pendingReminders.release(sessionId, reservedIds);
      }

      const hasReminderCustom = matchedMeta.size > 0 && customFlags.some(Boolean);
      if (dismissedAt >= 0 || hasReminderCustom) {
        const rows = questions.map((item, idx) => ({
          index: idx,
          id: typeof item.id === "string" ? item.id : null,
          question: item.question,
          status: idx < answers.length ? "answered" : idx === dismissedAt ? "dismissed" : "not_shown",
          answer: idx < answers.length ? answers[idx] : null,
          custom: idx < answers.length ? customFlags[idx] : false,
        }));
        return {
          content: [{ type: "text", text: JSON.stringify({ format: PI_STRUCTURED_FORMAT, rows }) }],
          details: {
            questions: questions.map((item) => item.question),
            answers,
            ...(dismissedAt >= 0 ? { dismissedAt } : {}),
            rows,
          },
        };
      }

      const lines = questions.map((item, idx) => `"${item.question}"="${answers[idx]}"`);
      return {
        content: [{ type: "text", text: lines.join("\n") }],
        details: {
          questions: questions.map((item) => item.question),
          answers,
        },
      };
    },
  };
}
