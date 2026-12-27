import { readJsonlDelta } from "./shared/jsonl.mjs";
import { safeIdentifier } from "./shared/host-adapter.mjs";
import { selectCompletedMessages } from "./shared/parts-transcript.mjs";
import { normalizeStrictCwd } from "./shared/recall-workspace.mjs";
import { createPathYReminderRenderer } from "./shared/reminder-prompt.mjs";

// OpenCode 没有转写文件：插件在会话空闲时把已完成的消息原样镜像成一条条 {info, parts}（共享库 parts-transcript.mjs），
// 之后与 Codex / Claude Code 同一条路：按游标读增量、剥掉我们注入的块、进 outbox、送回服务（协议 opencode）。

export const hostAdapter = Object.freeze({
  host: "opencode",
  protocol: "opencode",
  requireWorkspaceScope: true,
  isolateReminderBudget: true,
  // agent 向人提问、等人作答的工具（裁定 64；OpenCode 的 question 工具）
  questionTool: "question",
  renderReminderInstruction: createPathYReminderRenderer({
    questionTool: "question",
    supportsQuestionId: false,
    allowNaturalQuestion: false,
    supportsHeader: true,
    supportsDescription: true,
    singleSelectField: "multiple: false",
  }),
  nativeSessionId(input) { return safeIdentifier(input?.session_id); },
  // task 工具起的子会话（有父会话）不进记忆：它的提示是主 agent 写的任务，结果已回到主会话
  isSubagent(input) { return Boolean(input?.parent_id); },
  conversationId(input) { return `opencode-${this.nativeSessionId(input)}`; },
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
      selectCompleted: (records) => selectCompletedMessages(records, injectionReceipts),
    });
  },
});
