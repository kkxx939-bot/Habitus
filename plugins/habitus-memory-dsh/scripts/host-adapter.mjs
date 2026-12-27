import { stripInjectionReceipts } from "./shared/injection-receipt.mjs";
import { readJsonlDelta } from "./shared/jsonl.mjs";
import { completedTurns, safeIdentifier } from "./shared/host-adapter.mjs";
import { isRecallToolOutputContent, isRecallWorkspaceTool, normalizeStrictCwd } from "./shared/recall-workspace.mjs";
import { createPathYReminderRenderer } from "./shared/reminder-prompt.mjs";
import { findSessionLog, mirrorEvents, mirrorPath, readSessionHeader, readSessionLog, sessionsRoot } from "./session-log.mjs";

const CAPTURE_ACTIONS = new Set(["stop", "session-end", "pre-compact"]);

// DeepSeek Harness 经它的 Claude Code hook 桥（@deepseek-ai/dsh-hooks-claude-code）跑这几个 hook：人说话时注入
// （hookSpecificOutput.additionalContext，与 Claude Code 同形）；SessionStart / Stop 时把会话日志镜像成本地 JSONL、按游标送回
// （协议 dsh）。桥不支持 PreCompact / SessionEnd（压缩只在表层替换，原始事件仍留在日志里，不需要压缩前抢救）：会话状态与镜像的退场
// 放在 SessionStart 的后台（retiresOnSessionStart），"会话不在了"看 dsh 的会话日志还在不在（镜像是插件自己的文件，不能拿它判）。
// 子代理是独立的子会话（会话头带 parentSession）：不进记忆——不镜像、不送、不召回、不取提醒。
// 待实测：桥的 agent/pre-step 不分消息来源，注入的上下文、steer 消息可能再触发一次 UserPromptSubmit。

function collectDshToolIds(records) {
  const recallIds = new Set();
  const nonRecallIds = new Set();
  for (const record of records) {
    if (record?.type === "tool/call") {
      const id = record.data?.callId || record.data?.toolCallId || record.data?.id;
      const name = record.data?.name || record.data?.toolName;
      if (typeof id === "string" && id.trim()) {
        if (isRecallWorkspaceTool(name)) recallIds.add(id.trim());
        else nonRecallIds.add(id.trim());
      }
    } else if (record?.type === "assistant/message" && Array.isArray(record?.data?.message?.content)) {
      for (const block of record.data.message.content) {
        if (block?.type !== "tool-call" || typeof block.id !== "string" || !block.id.trim()) continue;
        if (isRecallWorkspaceTool(block?.name)) recallIds.add(block.id.trim());
        else nonRecallIds.add(block.id.trim());
      }
    }
  }
  return { recallIds, nonRecallIds };
}

function stripDshRecallRecord(record, recallIds, nonRecallIds) {
  if (record?.type === "tool/call" && isRecallWorkspaceTool(record?.data?.name || record?.data?.toolName)) return null;
  if (record?.type === "tool/result") {
    const callId = typeof record?.data?.message?.toolCallId === "string" ? record.data.message.toolCallId.trim() : "";
    const resultTool = record?.data?.message?.toolName || record?.data?.message?.name || record?.data?.toolName || record?.data?.name;
    if (isRecallWorkspaceTool(resultTool)) return null;
    if (callId && recallIds.has(callId)) return null;
    if (callId && nonRecallIds.has(callId)) return record;
    if (isRecallToolOutputContent(record?.data?.message?.content)) return null;
    return record;
  }
  if (record?.type === "assistant/message" && Array.isArray(record?.data?.message?.content)) {
    const content = record.data.message.content;
    const filtered = content.filter((block) => !(block?.type === "tool-call" && isRecallWorkspaceTool(block?.name)));
    if (filtered.length === content.length) return record;
    return {
      ...record,
      data: {
        ...record.data,
        message: { ...record.data.message, content: filtered },
      },
    };
  }
  return record;
}

function hasPersistableDshRecord(record) {
  if (record?.type === "user/message") {
    const kind = record?.data?.source?.kind;
    if (!["user", "user-question-reply"].includes(kind)) return false;
    const content = record?.data?.content;
    if (typeof content === "string") return Boolean(content.trim());
    return Array.isArray(content) && content.some((b) => b?.type === "text" && typeof b.text === "string" && Boolean(b.text.trim()));
  }
  if (record?.type === "tool/result") return Boolean(record?.data?.message?.toolCallId);
  if (record?.type === "assistant/message") {
    const msg = record?.data?.message;
    if (!msg) return false;
    if (typeof msg.content === "string" && msg.content.trim()) return true;
    if (Array.isArray(msg.content) && msg.content.some((b) => (b?.type === "text" && typeof b.text === "string" && b.text.trim()) || b?.type === "tool-call")) {
      return true;
    }
    return Boolean(msg.error || record?.data?.error || msg.errorMessage || record?.data?.errorMessage);
  }
  return false;
}

function selectCompleted(records, injectionReceipts) {
  const { recallIds, nonRecallIds } = collectDshToolIds(records);
  const accepted = [];
  const boundaries = [];
  let turnStart = 0;
  let turnStrippedRecall = false;
  let pendingSessionHeader = null;
  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (record == null) continue;
    const afterReceipt = stripInjectionReceipts(record, injectionReceipts).value;
    const cleaned = stripDshRecallRecord(afterReceipt, recallIds, nonRecallIds);
    if (cleaned !== afterReceipt) turnStrippedRecall = true;
    if (cleaned != null) accepted.push(cleaned);
    if (record.type === "turn/end") {
      const slice = accepted.slice(turnStart);
      if (turnStrippedRecall && !slice.some(hasPersistableDshRecord)) {
        const sessionHeader = slice.find((item) => item?.type === "session" && Object.prototype.hasOwnProperty.call(item, "cwd"));
        if (sessionHeader && !pendingSessionHeader) pendingSessionHeader = sessionHeader;
        accepted.length = turnStart;
      } else if (pendingSessionHeader && slice.some(hasPersistableDshRecord)) {
        accepted.splice(turnStart, 0, pendingSessionHeader);
        pendingSessionHeader = null;
      }
      boundaries.push({ consumedCount: index + 1, recordCount: accepted.length });
      turnStart = accepted.length;
      turnStrippedRecall = false;
    }
  }
  const result = completedTurns(accepted, boundaries);
  return pendingSessionHeader ? { ...result, carryRecords: [pendingSessionHeader] } : result;
}

async function sessionLogExists(sessionId, env) {
  return (await findSessionLog(sessionId, sessionsRoot(env))) != null;
}

export function createDshAdapter({ readLog = readSessionLog, readHeader, logExists = sessionLogExists, env = process.env } = {}) {
  const hasDedicatedHeaderReader = typeof readHeader === "function" || readLog === readSessionLog;
  const loadHeader = typeof readHeader === "function"
    ? readHeader
    : (readLog === readSessionLog ? readSessionHeader : async (id, targetEnv) => (await readLog(id, targetEnv))?.header ?? null);
  return Object.freeze({
    host: "dsh",
    protocol: "dsh",
    requireWorkspaceScope: true,
    isolateReminderBudget: true,
    questionTool: "ask_user_question",
    renderReminderInstruction: createPathYReminderRenderer({
      questionTool: "ask_user_question",
      supportsQuestionId: true,
      allowNaturalQuestion: true,
      supportsHeader: false,
      supportsDescription: true,
    }),
    retiresOnSessionStart: true,
    nativeSessionId(input) { return safeIdentifier(input?.session_id); },
    hostSessionId(input) { return typeof input?.session_id === "string" ? input.session_id : null; },
    // 没记下宿主会话 id 的老状态当它还在（不退场）
    async sessionExists(state) {
      if (typeof state?.hostSessionId !== "string" || !state.hostSessionId) return true;
      return logExists(state.hostSessionId, env);
    },
    conversationId(input) { return `dsh-${this.nativeSessionId(input)}`; },
    prompt(input) { return typeof input?.prompt === "string" ? input.prompt.trim() : ""; },
    cwd(input) { return normalizeStrictCwd(input?.cwd); },
    isSubagent(input) { return Boolean(input?.parent_session); },
    successOutput() { return {}; },
    contextOutput(context) {
      return { hookSpecificOutput: { hookEventName: "UserPromptSubmit", additionalContext: context } };
    },
    // UserPromptSubmit / SessionStart / 后台 worker 只流式读第一行会话头（认子代理与兜底 header.cwd）、不解压整份日志、不镜像；
    // 只有前台采集步骤（stop / session-end / pre-compact）且非子代理才读完整事件并在跨进程会话锁内镜像（同时保留 header.cwd）
    async prepareInput(input, config, action, { isWorker = false } = {}) {
      const sessionId = typeof input?.session_id === "string" ? input.session_id : "";
      if (!sessionId) return input;
      const shouldMirror = !isWorker && CAPTURE_ACTIONS.has(action);
      let parent;
      let headerCwd;
      let headerCwdInvalid = false;
      const readHeaderCwd = (hdr) => {
        if (hdr == null || hdr.cwd === undefined || hdr.cwd === null) return;
        const valid = normalizeStrictCwd(hdr.cwd);
        if (valid) { headerCwd = valid; headerCwdInvalid = false; }
        else { headerCwd = undefined; headerCwdInvalid = true; }
      };
      if (!shouldMirror) {
        const header = await loadHeader(sessionId, env);
        parent = typeof header?.parentSession === "string" && header.parentSession ? header.parentSession : undefined;
        readHeaderCwd(header);
      } else if (hasDedicatedHeaderReader) {
        const header = await loadHeader(sessionId, env);
        parent = typeof header?.parentSession === "string" && header.parentSession ? header.parentSession : undefined;
        readHeaderCwd(header);
        if (!parent) {
          const { header: fullHeader, events } = await readLog(sessionId, env);
          parent = typeof fullHeader?.parentSession === "string" && fullHeader.parentSession ? fullHeader.parentSession : parent;
          if (fullHeader?.cwd !== undefined && fullHeader?.cwd !== null) readHeaderCwd(fullHeader);
          if (!parent) await mirrorEvents(config.stateRoot, sessionId, events, fullHeader ?? header);
        }
      } else {
        const { header, events } = await readLog(sessionId, env);
        parent = typeof header?.parentSession === "string" && header.parentSession ? header.parentSession : undefined;
        readHeaderCwd(header);
        if (!parent) await mirrorEvents(config.stateRoot, sessionId, events, header);
      }
      const hasExplicitInputCwd = input != null && input.cwd !== undefined && input.cwd !== null;
      const validInputCwd = hasExplicitInputCwd ? normalizeStrictCwd(input.cwd) : null;
      const cwdState = hasExplicitInputCwd
        ? (validInputCwd ? { cwd: validInputCwd } : { cwdInvalid: true })
        : (headerCwd ? { cwd: headerCwd } : (headerCwdInvalid ? { cwdInvalid: true } : {}));
      const { cwd: _ignoredCwd, cwdInvalid: _ignoredInvalid, ...restInput } = input && typeof input === "object" ? input : {};
      return { ...restInput, ...cwdState, transcript_path: mirrorPath(config.stateRoot, sessionId), parent_session: parent };
    },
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
}

export const hostAdapter = createDshAdapter();
