// 只读工作区记忆查询工具（M1）：向本地 Habitus 服务发起严格分仓 + fail_closed 查询，
// 返回带 <history_reference trust="untrusted-data-only" outcome="..." workspace="..."> 包裹的本仓/全局历史参考。
// 缺 cwd、服务无 workspace_scope_v1 或检索降级时明确返回 degraded 说明，不猜测、不越仓。

export const RECALL_WORKSPACE_TOOL = "habitus_recall_workspace";

const PARAMETERS = {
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
};

function escapeAttr(value) {
  return String(value || "")
    .replaceAll("&", "&amp;")
    .replaceAll('"', "&quot;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderDegraded(reason, detail) {
  const extra = detail ? ` (${detail})` : "";
  return [
    `<history_reference trust="untrusted-data-only" outcome="degraded" reason="${escapeAttr(reason)}">`,
    `Workspace history recall is currently unavailable: ${reason}${extra}.`,
    "Do not invent past conventions or pull history from other repositories; rely strictly on the current live workspace and ask the user if needed.",
    "</history_reference>",
  ].join("\n");
}

export function recallWorkspaceTool({ pluginCore, hostAdapter, resolveInput }) {
  return {
    name: RECALL_WORKSPACE_TOOL,
    label: "Recall workspace memory",
    description: "Read-only lookup of Habitus long-term memory and past session summaries strictly scoped to the current workspace (and explicit global preferences). "
      + "Use on demand when you need repository-specific conventions, commands, prohibitions, or prior task context.",
    parameters: PARAMETERS,
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const value = resolveInput(ctx);
      if (!value) {
        return {
          content: [{ type: "text", text: renderDegraded("no_active_session") }],
          details: { outcome: "degraded", safeToUse: false, reason: "no_active_session" },
        };
      }
      const query = typeof params?.query === "string" ? params.query.trim() : "";
      if (!query) {
        return {
          content: [{ type: "text", text: renderDegraded("empty_query") }],
          details: { outcome: "degraded", safeToUse: false, reason: "empty_query" },
        };
      }
      let result;
      try {
        result = await pluginCore.recallWorkspace(hostAdapter, value, { query, includeProfile: false });
      } catch (error) {
        const message = error?.message || String(error);
        return {
          content: [{ type: "text", text: renderDegraded("recall_error", message) }],
          details: { outcome: "degraded", safeToUse: false, reason: "recall_error" },
        };
      }
      if (!result.ok || !result.safeToUse) {
        return {
          content: [{ type: "text", text: renderDegraded(result.reason || "recall_degraded", result.detail) }],
          details: { outcome: "degraded", safeToUse: false, reason: result.reason || "recall_degraded", notes: result.notes || [] },
        };
      }
      const wsAttr = escapeAttr(result.workspace || value.cwd || "");
      const outcome = result.outcome === "grounded" && result.context ? "grounded" : "empty";
      const rawBody = outcome === "grounded"
        ? result.context
        : "(No matching workspace or global history found for this query.)";
      const body = String(rawBody).replaceAll(/<\/history_reference/gi, "&lt;/history_reference");
      const wrapped = `<history_reference trust="untrusted-data-only" outcome="${outcome}" workspace="${wsAttr}">\n${body}\n</history_reference>`;
      return {
        content: [{ type: "text", text: wrapped }],
        details: { outcome, safeToUse: true, workspace: result.workspace || value.cwd || "", notes: result.notes || [] },
      };
    },
  };
}
