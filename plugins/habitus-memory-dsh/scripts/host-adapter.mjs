import { stripInjectionReceipts } from "./shared/injection-receipt.mjs";
import { readJsonlDelta } from "./shared/jsonl.mjs";
import { completedTurns, safeIdentifier } from "./shared/host-adapter.mjs";
import { findSessionLog, mirrorEvents, mirrorPath, readSessionHeader, readSessionLog, sessionsRoot } from "./session-log.mjs";

const CAPTURE_ACTIONS = new Set(["stop", "session-end", "pre-compact"]);

// DeepSeek Harness 经它的 Claude Code hook 桥（@deepseek-ai/dsh-hooks-claude-code）跑这几个 hook：人说话时注入
// （hookSpecificOutput.additionalContext，与 Claude Code 同形）；SessionStart / Stop 时把会话日志镜像成本地 JSONL、按游标送回
// （协议 dsh）。桥不支持 PreCompact / SessionEnd（压缩只在表层替换，原始事件仍留在日志里，不需要压缩前抢救）：会话状态与镜像的退场
// 放在 SessionStart 的后台（retiresOnSessionStart），"会话不在了"看 dsh 的会话日志还在不在（镜像是插件自己的文件，不能拿它判）。
// 子代理是独立的子会话（会话头带 parentSession）：不进记忆——不镜像、不送、不召回、不取提醒。
// 待实测：桥的 agent/pre-step 不分消息来源，注入的上下文、steer 消息可能再触发一次 UserPromptSubmit。

function selectCompleted(records, injectionReceipts) {
  const accepted = [];
  const boundaries = [];
  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (record == null) continue;
    accepted.push(stripInjectionReceipts(record, injectionReceipts).value);
    if (record.type === "turn/end") boundaries.push({ consumedCount: index + 1, recordCount: accepted.length });
  }
  return completedTurns(accepted, boundaries);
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
    questionTool: "ask_user_question",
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
    isSubagent(input) { return Boolean(input?.parent_session); },
    successOutput() { return {}; },
    contextOutput(context) {
      return { hookSpecificOutput: { hookEventName: "UserPromptSubmit", additionalContext: context } };
    },
    // UserPromptSubmit / SessionStart / 后台 worker 只流式读第一行会话头（认子代理）、不解压整份日志、不镜像；
    // 只有前台采集步骤（stop / session-end / pre-compact）且非子代理才读完整事件并在跨进程会话锁内镜像（同时保留 header.cwd）
    async prepareInput(input, config, action, { isWorker = false } = {}) {
      const sessionId = typeof input?.session_id === "string" ? input.session_id : "";
      if (!sessionId) return input;
      const shouldMirror = !isWorker && CAPTURE_ACTIONS.has(action);
      let parent;
      if (!shouldMirror) {
        const header = await loadHeader(sessionId, env);
        parent = typeof header?.parentSession === "string" && header.parentSession ? header.parentSession : undefined;
      } else if (hasDedicatedHeaderReader) {
        const header = await loadHeader(sessionId, env);
        parent = typeof header?.parentSession === "string" && header.parentSession ? header.parentSession : undefined;
        if (!parent) {
          const { header: fullHeader, events } = await readLog(sessionId, env);
          parent = typeof fullHeader?.parentSession === "string" && fullHeader.parentSession ? fullHeader.parentSession : parent;
          if (!parent) await mirrorEvents(config.stateRoot, sessionId, events, fullHeader ?? header);
        }
      } else {
        const { header, events } = await readLog(sessionId, env);
        parent = typeof header?.parentSession === "string" && header.parentSession ? header.parentSession : undefined;
        if (!parent) await mirrorEvents(config.stateRoot, sessionId, events, header);
      }
      return { ...input, transcript_path: mirrorPath(config.stateRoot, sessionId), parent_session: parent };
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
