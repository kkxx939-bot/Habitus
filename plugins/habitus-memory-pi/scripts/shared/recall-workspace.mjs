// GENERATED FROM plugins/memory-plugin-shared/lib. DO NOT EDIT.
// 跨宿主共享的按需工作区召回核心（M1）：
// - 工具名匹配覆盖原生名（habitus_recall_workspace）与各宿主 MCP 命名空间前缀（mcp__*__habitus_recall_workspace、habitus_habitus_recall_workspace）；
// - 支持进程内带会话态（Pi）与独立 stdio MCP 无会话锁直查（Claude Code / Codex / ZCode / OpenCode / DSH / 通用开源 Agent）；
// - 严格分仓 + fail_closed + <history_reference trust="untrusted-data-only"> 防闭合注入转义。

import { WORKSPACE_SCOPE_FEATURE, hasFeature, requireCompatibleService } from "./compat.mjs";
import { HabitusServiceClient, errorText } from "./service-client.mjs";

export const RECALL_WORKSPACE_TOOL = "habitus_recall_workspace";
export const INVALID_CAPTURE_CWD = "unknown";
const OPENCODE_MCP_RECALL_TOOL = `habitus_${RECALL_WORKSPACE_TOOL}`;
const MAX_RECALL_QUERY_CHARS = 5_000;
// 拒绝会被 JS trim() / Python strip() 静默改写成另一目录的首尾空白，以及全部 C0/DEL/C1 控制字符（含 U+0085）
const DISALLOWED_CWD_CHAR = /[\u0000-\u001f\u007f-\u009f]/;

export function normalizeStrictCwd(value) {
  if (typeof value !== "string" || !value) return null;
  if (value !== value.trim() || DISALLOWED_CWD_CHAR.test(value)) return null;
  return value;
}

export const RECALL_WORKSPACE_DESCRIPTION =
  "Read-only lookup of Habitus long-term memory and past session summaries strictly scoped to the current workspace (and explicit global preferences). "
  + "Use on demand when you need repository-specific conventions, commands, prohibitions, or prior task context.";

export const RECALL_WORKSPACE_PARAMETERS = Object.freeze({
  type: "object",
  additionalProperties: false,
  properties: {
    query: {
      type: "string",
      minLength: 1,
      description: "Focused query describing what repository workflow, conventions, constraints, or past session context you need.",
    },
  },
  required: ["query"],
});

export function isRecallWorkspaceTool(name) {
  if (typeof name !== "string") return false;
  const cleaned = name.trim();
  if (cleaned === RECALL_WORKSPACE_TOOL || cleaned === OPENCODE_MCP_RECALL_TOOL) return true;
  return cleaned.startsWith("mcp__") && cleaned.endsWith(`__${RECALL_WORKSPACE_TOOL}`);
}

const HISTORY_REFERENCE_MARKER = '<history_reference trust="untrusted-data-only"';

// 识别跨批到达的孤立 habitus_recall_workspace 工具返回载荷（工具结果块里不带 toolName 的宿主用于防漏剥与防孤儿 400）
export function isRecallToolOutputContent(content) {
  if (typeof content === "string") return content.trimStart().startsWith(HISTORY_REFERENCE_MARKER);
  if (Array.isArray(content)) {
    const texts = content
      .filter((block) => block?.type === "text" && typeof block.text === "string" && block.text.trim())
      .map((block) => block.text.trimStart());
    return texts.length > 0 && texts.every((text) => text.startsWith(HISTORY_REFERENCE_MARKER));
  }
  return false;
}

function isHighSurrogate(code) { return code >= 0xd800 && code <= 0xdbff; }
function isLowSurrogate(code) { return code >= 0xdc00 && code <= 0xdfff; }

function safeSliceHead(text, limit) {
  if (limit <= 0) return "";
  if (text.length <= limit) return text;
  let end = limit;
  if (end > 0 && isHighSurrogate(text.charCodeAt(end - 1)) && isLowSurrogate(text.charCodeAt(end))) end -= 1;
  return text.slice(0, end);
}

function safeSliceTail(text, limit) {
  if (limit <= 0) return "";
  if (text.length <= limit) return text;
  let start = text.length - limit;
  if (start > 0 && isHighSurrogate(text.charCodeAt(start - 1)) && isLowSurrogate(text.charCodeAt(start))) start += 1;
  return text.slice(start);
}

export function condenseRecallQuery(prompt, maxChars = MAX_RECALL_QUERY_CHARS) {
  if (typeof prompt !== "string" || maxChars <= 0) return "";
  const normalized = typeof prompt.toWellFormed === "function" ? prompt.trim().toWellFormed() : prompt.trim();
  if (normalized.length <= maxChars) return normalized;
  if (maxChars <= 64) return safeSliceHead(normalized, maxChars).trimEnd();
  const half = Math.floor((maxChars - 40) / 2);
  const head = safeSliceHead(normalized, half).trimEnd();
  const tail = safeSliceTail(normalized, half).trimStart();
  const omitted = Math.max(1, normalized.length - head.length - tail.length);
  const marker = `\n…（中间省略 ${omitted} 字）…\n`;
  const combined = `${head}${marker}${tail}`;
  return combined.length <= maxChars ? combined : safeSliceHead(combined, maxChars);
}

function escapeAttr(value) {
  return String(value || "")
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

export function renderRecallDegraded(reason, detail) {
  const extra = detail ? ` (${detail})` : "";
  return [
    `<history_reference trust="untrusted-data-only" outcome="degraded" reason="${escapeAttr(reason)}">`,
    `Workspace history recall is currently unavailable: ${reason}${extra}.`,
    "Do not invent past conventions or pull history from other repositories; rely strictly on the current live workspace and ask the user if needed.",
    "</history_reference>",
  ].join("\n");
}

export function formatRecallToolText(result, fallbackWorkspace = "") {
  if (!result?.ok || !result?.safeToUse) {
    return renderRecallDegraded(result?.reason || "recall_degraded", result?.detail);
  }
  const wsAttr = escapeAttr(result.workspace || fallbackWorkspace || "");
  const outcome = result.outcome === "grounded" && result.context ? "grounded" : "empty";
  const rawBody = outcome === "grounded"
    ? result.context
    : "(No matching workspace or global history found for this query.)";
  const body = String(rawBody).replaceAll(/<\/history_reference/gi, "&lt;/history_reference");
  return `<history_reference trust="untrusted-data-only" outcome="${outcome}" workspace="${wsAttr}">\n${body}\n</history_reference>`;
}

function requestFailure(response) {
  return response?.status ? "request_failed" : "service_unavailable";
}

function failureDetail(response) {
  return response?.status ? `HTTP ${response.status}: ${errorText(response.error)}` : errorText(response?.error);
}

// 无会话锁工作区召回：供 stdio MCP 与 PluginCore.recallWorkspace 共用。
// state 为 null 时直发无 conversation_id 的严格分仓查询；protocol 提供时一并校验协议兼容性。
export async function executeRecallWorkspace(
  config,
  {
    query,
    cwd,
    state = null,
    protocol = null,
    includeProfile = false,
    scopeMode = null,
    timeoutMs,
  } = {},
  { service } = {},
) {
  const normalizedQuery = condenseRecallQuery(typeof query === "string" ? query : "");
  if (!normalizedQuery) {
    return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: "empty_query" };
  }
  const resolvedCwd = normalizeStrictCwd(cwd);
  if (!resolvedCwd) {
    return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: "missing_cwd" };
  }
  const client = service || new HabitusServiceClient(config);
  const resolvedTimeout = timeoutMs || config?.timeoutMs || 15_000;
  const capabilities = await client.capabilities(resolvedTimeout);
  if (!capabilities.ok) {
    return {
      ok: false,
      outcome: "degraded",
      safeToUse: false,
      context: "",
      notes: [],
      reason: requestFailure(capabilities),
      detail: errorText(capabilities.error),
    };
  }
  if (protocol) {
    try { requireCompatibleService(capabilities.result, protocol); }
    catch (error) {
      return {
        ok: false,
        outcome: "degraded",
        safeToUse: false,
        context: "",
        notes: [],
        reason: "service_incompatible",
        detail: error?.message || String(error),
      };
    }
  }
  if (!hasFeature(capabilities.result, WORKSPACE_SCOPE_FEATURE)) {
    return {
      ok: false,
      outcome: "degraded",
      safeToUse: false,
      context: "",
      notes: [],
      reason: "workspace_scope_unsupported",
    };
  }
  const ready = await client.ready(resolvedTimeout);
  if (!ready.ok || ready.result?.recall_ready !== true) {
    return {
      ok: false,
      outcome: "degraded",
      safeToUse: false,
      context: "",
      notes: [],
      reason: ready.ok ? "service_not_ready" : requestFailure(ready),
    };
  }
  const recallOpts = { cwd: resolvedCwd, failClosed: true, includeProfile };
  if (typeof scopeMode === "string" && scopeMode) recallOpts.scopeMode = scopeMode;
  const response = await client.recall(normalizedQuery, state, resolvedTimeout, recallOpts);
  if (!response.ok) {
    return {
      ok: false,
      outcome: "degraded",
      safeToUse: false,
      context: "",
      notes: [],
      reason: requestFailure(response),
      detail: failureDetail(response),
    };
  }
  const result = response.result || {};
  const safeToUse = result.safe_to_use === true;
  const outcome = typeof result.outcome === "string"
    ? result.outcome
    : (safeToUse ? (result.context ? "grounded" : "empty") : "degraded");
  const notes = Array.isArray(result.notes) ? result.notes : [];
  if (!safeToUse) {
    return {
      ok: false,
      outcome: "degraded",
      safeToUse: false,
      workspace: resolvedCwd,
      context: "",
      notes,
      reason: "recall_degraded",
    };
  }
  return {
    ok: true,
    outcome,
    safeToUse: true,
    workspace: resolvedCwd,
    context: typeof result.context === "string" ? result.context : "",
    notes,
  };
}
