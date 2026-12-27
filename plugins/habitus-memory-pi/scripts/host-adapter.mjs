import { stripInjectionReceipts } from "./shared/injection-receipt.mjs";
import { readJsonlDelta } from "./shared/jsonl.mjs";
import { completedTurns, safeIdentifier } from "./shared/host-adapter.mjs";
import { QUESTION_TOOL } from "./question-tool.mjs";
import { isRecallWorkspaceTool, normalizeStrictCwd } from "./shared/recall-workspace.mjs";
import { renderPiReminderInstruction } from "./reminder-prompt.mjs";

// pi 自己把会话落成 JSONL（`~/.pi/agent/sessions/.../<时刻>_<会话 id>.jsonl`，只追加；迁移、分叉时整份重写，游标按前缀认出来）：
// 直接读它，与 Codex / Claude Code 同一条路——按游标读增量、进 outbox、送回服务（协议 pi）。
// 一轮读到最后一条"说完了"的助手消息为止，只切在一轮结束处（裁定 69）：stopReason 是 toolUse（还要跑工具）或 pending 的不算说完；
// error / length 的答复若之后有一条把它从上下文里拿掉的 context_edit（targetId 指它、replacement 为 null），也不算——
// pi 要接着做同一轮：可重试的错误等一会儿重试，上下文溢出或截断先自动压缩再 agent.continue()，两条路都先写这条 context_edit
// （agent-session.ts _omitRecoveryAttempt）；不再重试的 error / length 不写它，那一轮就到此结束。

function retriedAttempts(records) {
  const omitted = new Set();
  for (const record of records) {
    if (record?.type === "context_edit" && record.replacement === null && typeof record.targetId === "string") {
      omitted.add(record.targetId);
    }
  }
  return omitted;
}

function settledAssistant(record, retried) {
  if (record?.type !== "message" || record.message?.role !== "assistant") return false;
  const stopReason = record.message?.stopReason;
  if (["toolUse", "pending"].includes(stopReason)) return false;
  return !(["error", "length"].includes(stopReason) && retried.has(record.id));
}

function collectRecallCallIds(records) {
  const ids = new Set();
  for (const record of records) {
    if (record?.type !== "message" || record.message?.role !== "assistant") continue;
    const content = record.message?.content;
    if (!Array.isArray(content)) continue;
    for (const block of content) {
      if (block?.type === "toolCall" && isRecallWorkspaceTool(block?.name) && typeof block?.id === "string" && block.id.trim()) {
        ids.add(block.id.trim());
      }
    }
  }
  return ids;
}

function stripRecallRecord(record, recallCallIds, isBoundary) {
  if (record?.type !== "message" || !record.message || typeof record.message !== "object") return record;
  const msg = record.message;
  if (msg.role === "toolResult") {
    const callId = typeof msg.toolCallId === "string" ? msg.toolCallId.trim() : "";
    if (isRecallWorkspaceTool(msg.toolName) || (callId && recallCallIds.has(callId))) return null;
    return record;
  }
  if (msg.role === "assistant" && Array.isArray(msg.content)) {
    const filtered = msg.content.filter((block) => !(block?.type === "toolCall" && isRecallWorkspaceTool(block?.name)));
    if (filtered.length === msg.content.length) return record;
    if (filtered.length > 0) return { ...record, message: { ...msg, content: filtered } };
    // 终态助手记录（stop/error/length 且未重试）即使被剥空也保留骨架，确保后端准确关闭 in_turn 与保留 stopReason
    if (isBoundary) return { ...record, message: { ...msg, content: [] } };
    return null;
  }
  return record;
}

function hasPersistableText(content) {
  if (typeof content === "string") return Boolean(content.trim());
  if (!Array.isArray(content)) return false;
  return content.some((block) => block?.type === "text" && typeof block?.text === "string" && Boolean(block.text.trim()));
}

function isPersistableRecord(record, retried) {
  if (record?.type !== "message" || !record.message || typeof record.message !== "object") return false;
  const msg = record.message;
  if (msg.role === "user") return hasPersistableText(msg.content);
  if (msg.role === "toolResult") return typeof msg.toolCallId === "string" && Boolean(msg.toolCallId.trim());
  if (msg.role === "assistant") {
    if (Array.isArray(msg.content) && msg.content.some((b) => (b?.type === "text" && typeof b?.text === "string" && b.text.trim()) || b?.type === "toolCall")) {
      return true;
    }
    if (typeof msg.content === "string" && msg.content.trim()) return true;
    const stop = msg.stopReason;
    return (["error", "length", "aborted"].includes(stop) || Boolean(msg.errorMessage || msg.error)) && !retried.has(record.id);
  }
  return false;
}

function selectCompleted(records, injectionReceipts) {
  const retried = retriedAttempts(records);
  const recallCallIds = collectRecallCallIds(records);
  const accepted = [];
  const boundaries = [];
  let turnStart = 0;
  let pendingSessionHeader = null;
  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (record == null) continue;
    const isBoundary = settledAssistant(record, retried);
    const cleaned = stripInjectionReceipts(record, injectionReceipts).value;
    const kept = stripRecallRecord(cleaned, recallCallIds, isBoundary);
    if (kept != null) accepted.push(kept);
    if (isBoundary) {
      const slice = accepted.slice(turnStart);
      if (!slice.some((item) => isPersistableRecord(item, retried))) {
        const sessionHeader = slice.find((item) => item?.type === "session" && Object.prototype.hasOwnProperty.call(item, "cwd"));
        if (sessionHeader && !pendingSessionHeader) pendingSessionHeader = sessionHeader;
        accepted.length = turnStart;
      } else if (pendingSessionHeader) {
        accepted.splice(turnStart, 0, pendingSessionHeader);
        pendingSessionHeader = null;
      }
      boundaries.push({ consumedCount: index + 1, recordCount: accepted.length });
      turnStart = accepted.length;
    }
  }
  const result = completedTurns(accepted, boundaries);
  return pendingSessionHeader ? { ...result, carryRecords: [pendingSessionHeader] } : result;
}

export const hostAdapter = Object.freeze({
  host: "pi",
  protocol: "pi",
  requireWorkspaceScope: true,
  isolateReminderBudget: true,
  // pi 没有内置的提问工具：插件注册的那一个（scripts/question-tool.mjs）
  questionTool: QUESTION_TOOL,
  renderReminderInstruction: renderPiReminderInstruction,
  nativeSessionId(input) { return safeIdentifier(input?.session_id); },
  conversationId(input) { return `pi-${this.nativeSessionId(input)}`; },
  prompt(input) { return typeof input?.prompt === "string" ? input.prompt.trim() : ""; },
  cwd(input) { return normalizeStrictCwd(input?.cwd); },
  successOutput() { return {}; },
  contextOutput(context) { return { context }; },
  transcriptPath(input) {
    return typeof input?.transcript_path === "string" && input.transcript_path ? input.transcript_path : null;
  },
  readTranscriptDelta(input, cursor, config, injectionReceipts) {
    return readJsonlDelta(this.transcriptPath(input), cursor, {
      maxBytes: config.maxTranscriptBytes,
      selectCompleted: (records) => selectCompleted(records, injectionReceipts),
    });
  },
});
