import { hasMeaningfulMessageContent, stripInjectionReceipts } from "./shared/injection-receipt.mjs";
import { readFirstRecord, readJsonlDelta } from "./shared/jsonl.mjs";
import { completedTurns, safeIdentifier } from "./shared/host-adapter.mjs";
import { filterCarriedContextForRecords } from "./shared/plugin-core.mjs";
import { isRecallToolOutputContent, isRecallWorkspaceTool, normalizeStrictCwd } from "./shared/recall-workspace.mjs";
import { createPathYReminderRenderer } from "./shared/reminder-prompt.mjs";

const CODEX_NON_TURN_USER_PREFIXES = [
  "<environment_context",
  "<external_codex",
  "<recommended_plugins",
  "<user_instructions",
  "# AGENTS.md instructions",
  "<skill>",
  "<in-app-browser",
  "<user_shell_command",
  "<subagent_notification",
  "<send_user_message_question_reply",
];

function messageText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => (typeof block === "string" ? block : typeof block?.text === "string" ? block.text : ""))
    .filter(Boolean)
    .join("\n");
}

function isTurnAborted(item) {
  return item?.type === "message"
    && item?.role === "user"
    && messageText(item.content).trimStart().startsWith("<turn_aborted");
}

function startsNewUserTurn(cleanedItem, injectionOnly) {
  if (injectionOnly || cleanedItem?.type !== "message" || cleanedItem?.role !== "user") return false;
  const text = messageText(cleanedItem.content).trimStart();
  if (!text) return false;
  return !CODEX_NON_TURN_USER_PREFIXES.some((prefix) => text.startsWith(prefix));
}

// 一批只切在一轮结束处：Codex 给每一轮的最终答复标 phase = "final_answer"（本机 0.147–0.162 的 74 个做完的轮，每轮恰好
// 一条、都是最后一条答复）。中途的进度答复不切——压缩前（PreCompact）也只送已经结束的轮，做到一半的那一轮留在转写文件里，
// 等它做完连同压缩后的那一半一起送；一轮不再被拆成两批（裁定 69：一轮 = 宿主的一轮）。
// skipped 里的是原样超过读取额度、没读的行（jsonl.mjs），看不到内容：它可能就是挂着的那个工具调用的输出，越过它时挂着的全部放下，
// 不然这一轮再也等不到输出、这个会话往后一轮都切不出来；同理，遇到新轮（task_started / turn_context / 新用户话）或打断
// （turn_aborted / <turn_aborted> / task_complete）时清空上一轮残留的未闭合工具调用，避免一次打断让后续所有轮永久停采
function collectCodexToolIds(records) {
  const recallIds = new Set();
  const nonRecallIds = new Set();
  for (const record of records) {
    const item = record?.type === "response_item" ? record.payload : null;
    if (!item || !["function_call", "custom_tool_call", "tool_search_call"].includes(item.type)) continue;
    const callId = item.call_id || item.id;
    if (typeof callId !== "string" || !callId.trim()) continue;
    const cleaned = callId.trim();
    if (item.type !== "tool_search_call" && isRecallWorkspaceTool(item.name)) recallIds.add(cleaned);
    else nonRecallIds.add(cleaned);
  }
  return { recallIds, nonRecallIds };
}

function isCodexRecallRecord(record, recallIds, nonRecallIds) {
  const item = record?.type === "response_item" ? record.payload : null;
  if (!item) return false;
  if (["function_call", "custom_tool_call"].includes(item.type)) {
    return isRecallWorkspaceTool(item.name);
  }
  if (["function_call_output", "custom_tool_call_output"].includes(item.type)) {
    const callId = typeof (item.call_id || item.id) === "string" ? (item.call_id || item.id).trim() : "";
    if (callId && recallIds.has(callId)) return true;
    if (callId && nonRecallIds.has(callId)) return false;
    return isRecallToolOutputContent(item.output ?? item.result);
  }
  return false;
}

function mergeCodexPendingContext(existing, slice) {
  let sessionMeta = existing.find((r) => r?.type === "session_meta") || null;
  let turnCtx = existing.find((r) => r?.type === "turn_context") || null;
  for (const rec of slice) {
    if (rec?.type === "session_meta" && !sessionMeta) sessionMeta = rec;
    else if (rec?.type === "turn_context" && rec?.payload && typeof rec.payload === "object" && "cwd" in rec.payload) {
      turnCtx = rec;
    }
  }
  return [sessionMeta, turnCtx].filter(Boolean);
}

const CODEX_HOST_CONTEXT_PREFIXES = [
  "<environment_context",
  "<external_codex",
  "<recommended_plugins",
  "<user_instructions",
  "# AGENTS.md instructions",
  "<skill>",
  "<in-app-browser",
  "<turn_aborted",
  "<user_shell_command",
];

function hasPersistableCodexRecord(record) {
  if (record?.type === "event_msg") return record?.payload?.type === "sub_agent_activity";
  if (record?.type !== "response_item") return false;
  const item = record.payload;
  if (!item || typeof item !== "object") return false;
  if (item.type === "message") {
    if (!["user", "assistant"].includes(item.role)) return false;
    const text = messageText(item.content).trim();
    if (!text) return false;
    if (item.role === "user" && CODEX_HOST_CONTEXT_PREFIXES.some((prefix) => text.startsWith(prefix))) return false;
    return true;
  }
  if (item.type === "agent_message") return Boolean(messageText(item.content).trim());
  if (item.type === "sub_agent_activity") return true;
  return [
    "function_call", "custom_tool_call", "tool_search_call",
    "function_call_output", "custom_tool_call_output", "tool_search_output",
  ].includes(item.type);
}

function selectCompleted(records, injectionReceipts, { skipped = new Set() } = {}) {
  const { recallIds, nonRecallIds } = collectCodexToolIds(records);
  const accepted = [];
  const pending = new Set();
  const boundaries = [];
  let turnStart = 0;
  let turnStrippedRecall = false;
  let pendingContext = [];
  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (skipped.has(index)) pending.clear();
    if (record == null) continue;
    const eventType = record?.type === "event_msg" ? record.payload?.type : null;
    if (["task_started", "turn_aborted", "task_complete"].includes(eventType) || record?.type === "turn_context") {
      pending.clear();
    }
    const item = record?.type === "response_item" ? record.payload : null;
    const itemType = item?.type;
    if (isTurnAborted(item)) pending.clear();
    if (["function_call", "custom_tool_call", "tool_search_call"].includes(itemType)) {
      const callId = item.call_id || item.id;
      if (typeof callId === "string" && callId) pending.add(callId);
    } else if (["function_call_output", "custom_tool_call_output", "tool_search_output"].includes(itemType)) {
      const callId = item.call_id || item.id;
      if (typeof callId === "string") pending.delete(callId);
    }
    const stripped = stripInjectionReceipts(record, injectionReceipts);
    const cleanedItem = stripped.value?.type === "response_item" ? stripped.value.payload : null;
    const injectionOnly = stripped.removed
      && cleanedItem?.type === "message"
      && !hasMeaningfulMessageContent(cleanedItem.content);
    if (startsNewUserTurn(cleanedItem, injectionOnly)) pending.clear();
    const recallDropped = !injectionOnly && isCodexRecallRecord(stripped.value, recallIds, nonRecallIds);
    if (recallDropped) turnStrippedRecall = true;
    if (!injectionOnly && !recallDropped) accepted.push(stripped.value);
    if (itemType === "message" && item?.role === "assistant" && item?.phase === "final_answer" && pending.size === 0) {
      const slice = accepted.slice(turnStart);
      if (turnStrippedRecall && !slice.some(hasPersistableCodexRecord)) {
        pendingContext = mergeCodexPendingContext(pendingContext, slice);
        accepted.length = turnStart;
      } else if (pendingContext.length > 0 && slice.some(hasPersistableCodexRecord)) {
        const prefix = filterCarriedContextForRecords(pendingContext, slice);
        if (prefix.length > 0) accepted.splice(turnStart, 0, ...prefix);
        pendingContext = [];
      }
      boundaries.push({ consumedCount: index + 1, recordCount: accepted.length });
      turnStart = accepted.length;
      turnStrippedRecall = false;
    }
  }
  const result = completedTurns(accepted, boundaries);
  return pendingContext.length > 0 ? { ...result, carryRecords: pendingContext } : result;
}

export const hostAdapter = Object.freeze({
  host: "codex",
  protocol: "codex_rollout",
  requireWorkspaceScope: true,
  isolateReminderBudget: true,
  // agent 向人提问、等人作答的工具（裁定 64）：CLI 是 request_user_input，Desktop 用 request_user_input_async
  questionTool: "request_user_input（Desktop 里是 request_user_input_async）",
  renderReminderInstruction: createPathYReminderRenderer({
    questionTool: "request_user_input（Desktop 里是 request_user_input_async）",
    supportsQuestionId: true,
    allowNaturalQuestion: false,
    supportsHeader: true,
    supportsDescription: true,
    dualSyncAsyncNote: true,
  }),
  nativeSessionId(input) { return safeIdentifier(input?.session_id || input?.conversation_id); },
  // 子代理线程不进记忆（提示是主 agent 写的任务，结果已回到主线程）。认法：hook 输入带 agent_id，或转写开头的 session_meta
  // 记着它是 spawn 出来的子线程（source.subagent.thread_spawn / thread_source = "subagent"；子线程 rollout 的 session_id 是
  // 父线程的，不能拿它认）。绝不用 session_meta.cwd 兜底缺失的 hook cwd：同会话切仓后 session_meta.cwd 已过期，缺 cwd 时严格跳过召回。
  async prepareInput(input) {
    const meta = await readFirstRecord(this.transcriptPath(input));
    const payload = meta?.type === "session_meta" ? meta.payload : null;
    const spawned = payload?.thread_source === "subagent" || (payload?.source != null && typeof payload.source === "object" && "subagent" in payload.source);
    // `codex exec` 的会话（脚本调用，不是他在说话）：session_meta.source 是 "exec"（Codex 的 SessionSource：cli / vscode /
    // exec / mcp / subagent{…}，与上面认子线程是同一个字段）
    const exec = payload?.source === "exec";
    if (!spawned && !exec) return input;
    return {
      ...input,
      ...(spawned ? { subagent_thread: true } : {}),
      ...(exec ? { exec_session: true } : {}),
    };
  },
  isSubagent(input) { return Boolean(input?.agent_id) || input?.subagent_thread === true; },
  isNonInteractive(input) { return input?.exec_session === true; },
  conversationId(input) { return `codex-${this.nativeSessionId(input)}`; },
  prompt(input) { return typeof input?.prompt === "string" ? input.prompt.trim() : ""; },
  cwd(input) { return normalizeStrictCwd(input?.cwd); },
  successOutput() { return {}; },
  contextOutput(context) {
    return { hookSpecificOutput: { hookEventName: "UserPromptSubmit", additionalContext: context } };
  },
  transcriptPath(input) {
    return typeof input?.transcript_path === "string" && input.transcript_path ? input.transcript_path : null;
  },
  readTranscriptDelta(input, cursor, config, injectionReceipts) {
    return readJsonlDelta(this.transcriptPath(input), cursor, {
      maxBytes: config.maxTranscriptBytes,
      selectCompleted: (records, segment) => selectCompleted(records, injectionReceipts, segment),
    });
  },
});
