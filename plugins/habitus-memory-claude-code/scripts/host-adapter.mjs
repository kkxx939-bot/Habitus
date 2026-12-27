import { hasMeaningfulMessageContent, stripInjectionReceipts } from "./shared/injection-receipt.mjs";
import { readJsonlDelta } from "./shared/jsonl.mjs";
import { completedTurns, safeIdentifier } from "./shared/host-adapter.mjs";
import { isRecallToolOutputContent, isRecallWorkspaceTool, normalizeStrictCwd } from "./shared/recall-workspace.mjs";
import { createPathYReminderRenderer } from "./shared/reminder-prompt.mjs";
import { zcodeAdapter } from "./zcode-adapter.mjs";

function conversational(record) {
  return ["user", "assistant"].includes(record?.type)
    && record?.isSidechain !== true
    && record?.isMeta !== true;
}

function accepted(record) {
  if (!conversational(record)) return false;
  return hasMeaningfulMessageContent(record?.message?.content);
}

// 工具调用只在主会话的 user / assistant 记录里配对：api-request-blob、isSidechain、isMeta 等记录会重复或带进旁路 tool_use，
// 算进去就会让 pending 再也清不空
function blocks(record) {
  const content = conversational(record) ? record?.message?.content : null;
  return Array.isArray(content) ? content : [];
}

function userText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => (typeof block === "string" ? block : block?.type === "text" && typeof block.text === "string" ? block.text : ""))
    .filter(Boolean)
    .join("\n");
}

function isTaskNotification(record) {
  if (record?.origin?.kind === "task-notification" || record?.turnOrigin === "task_notification") return true;
  return userText(record?.message?.content).trimStart().startsWith("<task-notification");
}

// 同一轮并发多工具调用的 tool_result 以及轮中后台任务通知（task-notification）都不能清空 pending；
// 新用户轮、用户打断（[Request interrupted...]）或压缩摘要开启时清空上一轮残留的未闭合 tool_use，免得后续轮永久停采
function resetsPending(record, strippedRecord) {
  if (record?.type !== "user" || (record?.message?.role && record.message.role !== "user")) return false;
  if (record?.isCompactSummary === true) return true;
  if (blocks(record).some((block) => block?.type === "tool_result")) return false;
  if (isTaskNotification(record)) return false;
  return hasMeaningfulMessageContent(strippedRecord?.message?.content);
}

// Claude Code 把一条答复的每个内容块（thinking、text、tool_use）各写成一条记录，每条都带这条答复的 stop_reason：
// 后面紧跟着同一 message.id 的记录时，这条答复还没写完（裁定 69：一轮不拆开）。段尾那条看不到后面：这一段停在读取额度上
// （more，后面还有没读到的记录）时当它还没写完，不在它后面切；读到了文件末尾才按它自己算
function continuesMessage(records, index, more) {
  const id = records[index]?.message?.id;
  if (typeof id !== "string" || !id) return false;
  for (let next = index + 1; next < records.length; next += 1) {
    if (records[next] == null || !conversational(records[next])) continue;
    return records[next].type === "assistant" && records[next].message?.id === id;
  }
  return more === true;
}

// 切点：没有挂着的工具调用、stop_reason 不是 tool_use、同一条答复后面没有别的块的答复之后。这也可能落在一轮中间（流式写下的
// 答复块 stop_reason 为空），压缩前送的那一批会把一轮拆开；但子代理一轮的最后一条答复 stop_reason 同样为空，不能只认 end_turn
// （2026-10-22 对本机 60 份转写试过：57 份会一条都送不出）。Claude Code 怎么认"一轮结束"待它的真实转写核清（待办），在那之前保持原样。
// skipped 里的是原样超过读取额度、没读的行（jsonl.mjs），看不到内容：它可能就是挂着的那个工具调用的结果（截图、读大文件），
// 越过它时挂着的全部放下，不然这一轮再也等不到结果、这个会话往后一轮都切不出来；一轮照样在之后第一条说完了的答复处结束
function collectClaudeToolIds(records) {
  const recallIds = new Set();
  const nonRecallIds = new Set();
  for (const record of records) {
    for (const block of blocks(record)) {
      if (block?.type !== "tool_use" || typeof block.id !== "string" || !block.id.trim()) continue;
      const cleaned = block.id.trim();
      if (isRecallWorkspaceTool(block?.name)) recallIds.add(cleaned);
      else nonRecallIds.add(cleaned);
    }
  }
  return { recallIds, nonRecallIds };
}

function stripClaudeRecallRecord(record, recallIds, nonRecallIds) {
  const content = record?.message?.content;
  if (!Array.isArray(content)) return record;
  const filtered = content.filter((block) => {
    if (block?.type === "tool_use" && isRecallWorkspaceTool(block?.name)) return false;
    if (block?.type === "tool_result") {
      const callId = typeof block?.tool_use_id === "string" ? block.tool_use_id.trim() : "";
      if (callId && recallIds.has(callId)) return false;
      if (callId && nonRecallIds.has(callId)) return true;
      if (isRecallToolOutputContent(block?.content)) return false;
    }
    return true;
  });
  if (filtered.length === content.length) return record;
  return { ...record, message: { ...record.message, content: filtered } };
}

function claudeUserTextAllowed(record, content) {
  if (record?.isCompactSummary === true) return false;
  if (record?.origin && typeof record.origin === "object" && typeof record.origin.kind === "string") return true;
  if (record?.turnOrigin === "sdk") return true;
  const first = typeof content === "string"
    ? content
    : Array.isArray(content)
      ? content.find((b) => b?.type === "text" && typeof b.text === "string")?.text
      : null;
  return typeof first === "string" && first.trimStart().startsWith("<bash-input>");
}

function hasPersistableClaudeRecord(record) {
  if (!conversational(record)) return false;
  const role = record?.message?.role;
  const content = record?.message?.content;
  if (role === "user") {
    if (typeof content === "string") return claudeUserTextAllowed(record, content) && Boolean(content.trim());
    if (!Array.isArray(content)) return false;
    const allowText = claudeUserTextAllowed(record, content);
    return content.some((b) => (
      (b?.type === "tool_result" && typeof b.tool_use_id === "string" && Boolean(b.tool_use_id.trim()))
      || (allowText && b?.type === "text" && typeof b.text === "string" && Boolean(b.text.trim()))
    ));
  }
  if (role === "assistant") {
    if (typeof content === "string") return Boolean(content.trim());
    if (!Array.isArray(content)) return false;
    return content.some((b) => (
      (b?.type === "text" && typeof b.text === "string" && Boolean(b.text.trim()))
      || (b?.type === "tool_use" && typeof b.id === "string" && Boolean(b.id.trim()))
    ));
  }
  return false;
}

function extractClaudeCwdAnchor(records) {
  let found = null;
  for (const record of records) {
    if (record && typeof record === "object" && Object.prototype.hasOwnProperty.call(record, "cwd")) {
      found = { cwd: record.cwd };
    }
  }
  return found;
}

function isSpokenClaudeUserRecord(record) {
  if (!conversational(record) || record?.type !== "user" || record?.message?.role !== "user") return false;
  const content = record.message.content;
  if (!claudeUserTextAllowed(record, content)) return false;
  if (typeof content === "string") return Boolean(content.trim());
  return Array.isArray(content) && content.some((b) => b?.type === "text" && typeof b.text === "string" && Boolean(b.text.trim()));
}

function hasRelevantClaudeCwdAnchor(records) {
  return records.some((r) => (
    r && typeof r === "object" && Object.prototype.hasOwnProperty.call(r, "cwd")
    && ((conversational(r) && r.type === "assistant") || isSpokenClaudeUserRecord(r))
  ));
}

function applyClaudeCwdAnchorToSlice(records, anchor) {
  if (!anchor || hasRelevantClaudeCwdAnchor(records)) return records;
  let userIdx = records.findIndex(isSpokenClaudeUserRecord);
  if (userIdx < 0) userIdx = records.findIndex((r) => r?.type === "user" && r?.message?.role === "user");
  if (userIdx < 0) return records;
  return records.map((r, idx) => (idx === userIdx ? { ...r, cwd: anchor.cwd } : r));
}

function selectCompleted(records, injectionReceipts, { more = false, skipped = new Set() } = {}) {
  const { recallIds, nonRecallIds } = collectClaudeToolIds(records);
  const selected = [];
  const pending = new Set();
  const boundaries = [];
  let turnStart = 0;
  let turnStrippedRecall = false;
  let turnRawCwdAnchor = null;
  let pendingCwdAnchor = null;
  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (skipped.has(index)) pending.clear();
    if (record == null || !conversational(record)) continue;
    if (Object.prototype.hasOwnProperty.call(record, "cwd")) turnRawCwdAnchor = { cwd: record.cwd };
    const stripped = stripInjectionReceipts(record, injectionReceipts);
    if (resetsPending(record, stripped.value)) pending.clear();
    for (const block of blocks(record)) {
      if (block?.type === "tool_use" && typeof block.id === "string") pending.add(block.id);
      if (block?.type === "tool_result" && typeof block.tool_use_id === "string") pending.delete(block.tool_use_id);
    }
    const cleaned = stripClaudeRecallRecord(stripped.value, recallIds, nonRecallIds);
    if (cleaned !== stripped.value) turnStrippedRecall = true;
    const stopReason = record?.message?.stop_reason;
    const isTurnEnd = (
      record?.type === "assistant"
      && record?.message?.role === "assistant"
      && stopReason !== "tool_use"
      && pending.size === 0
      && !continuesMessage(records, index, more)
    );
    if (accepted(cleaned)) {
      const terminalNormalized = (
        isTurnEnd
        && turnStrippedRecall
        && !hasPersistableClaudeRecord(cleaned)
        && cleaned?.message?.stop_reason == null
      )
        ? { ...cleaned, message: { ...cleaned.message, stop_reason: "end_turn" } }
        : cleaned;
      selected.push(terminalNormalized);
    } else if (isTurnEnd && (cleaned !== stripped.value || turnStrippedRecall)) {
      // 终态助手记录仅含被剥离的 recall tool_use 或空内容时保留带 stop_reason 的骨架，确保后端准确重置 assistant_active 并收轮
      const skeleton = cleaned?.message?.stop_reason == null
        ? { ...cleaned, message: { ...cleaned.message, stop_reason: "end_turn" } }
        : cleaned;
      selected.push(skeleton);
    }
    if (isTurnEnd) {
      const slice = selected.slice(turnStart);
      if (turnStrippedRecall && !slice.some(hasPersistableClaudeRecord)) {
        const anchor = turnRawCwdAnchor ?? extractClaudeCwdAnchor(slice);
        if (anchor != null) pendingCwdAnchor = anchor;
        selected.length = turnStart;
      } else if (slice.some(hasPersistableClaudeRecord)) {
        const effectiveAnchor = hasRelevantClaudeCwdAnchor(slice) ? null : (turnRawCwdAnchor ?? pendingCwdAnchor);
        if (effectiveAnchor != null) {
          const anchored = applyClaudeCwdAnchorToSlice(slice, effectiveAnchor);
          selected.splice(turnStart, slice.length, ...anchored);
        }
        pendingCwdAnchor = null;
      }
      boundaries.push({ consumedCount: index + 1, recordCount: selected.length });
      turnStart = selected.length;
      turnStrippedRecall = false;
      turnRawCwdAnchor = null;
    }
  }
  const result = completedTurns(selected, boundaries);
  return pendingCwdAnchor != null ? { ...result, carryCwdAnchor: { kind: "claude", anchor: pendingCwdAnchor } } : result;
}

export const claudeCodeAdapter = Object.freeze({
  host: "claude-code",
  protocol: "claude_code",
  requireWorkspaceScope: true,
  isolateReminderBudget: true,
  // agent 向人提问、等人作答的工具（裁定 64）
  questionTool: "AskUserQuestion",
  renderReminderInstruction: createPathYReminderRenderer({
    questionTool: "AskUserQuestion",
    supportsQuestionId: false,
    allowNaturalQuestion: false,
    supportsHeader: true,
    supportsDescription: true,
    singleSelectField: "multiSelect: false",
  }),
  nativeSessionId(input) { return safeIdentifier(input?.session_id); },
  // 子代理里触发的 hook 带 agent_id：子代理的会话不进记忆（它的提示是主 agent 写的任务，结果已回到主会话的转写里）
  isSubagent(input) { return Boolean(input?.agent_id); },
  // 非交互会话（`claude -p`、Agent SDK）不进记忆：Claude Code 启动时把入口写进 CLAUDE_CODE_ENTRYPOINT（非交互为 sdk-cli，
  // Agent SDK 自己设 sdk-ts / sdk-py），hook 进程继承它；转写里每条记录的 entrypoint 就是这个值（本机 17,921 份 sdk-cli 会话）
  isNonInteractive(_input, env = process.env) { return String(env.CLAUDE_CODE_ENTRYPOINT || "").startsWith("sdk-"); },
  conversationId(input) { return `claude-${this.nativeSessionId(input)}`; },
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
    // 只有 user / assistant 记录与切点、送出有关：api-request 之类的日志记录（本机一份转写里一轮夹着 140 MiB）不留、不占读取额度
    return readJsonlDelta(this.transcriptPath(input), cursor, {
      maxBytes: config.maxTranscriptBytes,
      relevant: conversational,
      selectCompleted: (records, segment) => selectCompleted(records, injectionReceipts, segment),
    });
  },
});

// 同一份插件也装在 ZCode 里（它认 Claude Code 的插件格式）：ZCode 给 hook 进程设 ZCODE_SESSION_ID，据此换成 ZCode 的适配器
export function selectHostAdapter(env = process.env) {
  return env.ZCODE_SESSION_ID ? zcodeAdapter : claudeCodeAdapter;
}

export const hostAdapter = selectHostAdapter();
