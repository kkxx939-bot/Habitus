// 只读工作区记忆查询工具（M1）：向本地 Habitus 服务发起严格分仓 + fail_closed 查询，
// 返回带 <history_reference trust="untrusted-data-only" outcome="..." workspace="..."> 包裹的本仓/全局历史参考。
// 缺 cwd、服务无 workspace_scope_v1 或检索降级时明确返回 degraded 说明，不猜测、不越仓。

import {
  RECALL_WORKSPACE_DESCRIPTION,
  RECALL_WORKSPACE_PARAMETERS,
  RECALL_WORKSPACE_TOOL,
  formatRecallToolText,
  renderRecallDegraded,
} from "./shared/recall-workspace.mjs";

export { RECALL_WORKSPACE_TOOL };

export function recallWorkspaceTool({ pluginCore, hostAdapter, resolveInput }) {
  return {
    name: RECALL_WORKSPACE_TOOL,
    label: "Recall workspace memory",
    description: RECALL_WORKSPACE_DESCRIPTION,
    parameters: RECALL_WORKSPACE_PARAMETERS,
    async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
      const value = resolveInput(ctx);
      if (!value) {
        return {
          content: [{ type: "text", text: renderRecallDegraded("no_active_session") }],
          details: { outcome: "degraded", safeToUse: false, reason: "no_active_session" },
        };
      }
      const query = typeof params?.query === "string" ? params.query.trim() : "";
      if (!query) {
        return {
          content: [{ type: "text", text: renderRecallDegraded("empty_query") }],
          details: { outcome: "degraded", safeToUse: false, reason: "empty_query" },
        };
      }
      let result;
      try {
        result = await pluginCore.recallWorkspace(hostAdapter, value, { query, includeProfile: false });
      } catch (error) {
        const message = error?.message || String(error);
        return {
          content: [{ type: "text", text: renderRecallDegraded("recall_error", message) }],
          details: { outcome: "degraded", safeToUse: false, reason: "recall_error" },
        };
      }
      if (!result.ok || !result.safeToUse) {
        return {
          content: [{ type: "text", text: formatRecallToolText(result, value.cwd || "") }],
          details: { outcome: "degraded", safeToUse: false, reason: result.reason || "recall_degraded", notes: result.notes || [] },
        };
      }
      const outcome = result.outcome === "grounded" && result.context ? "grounded" : "empty";
      return {
        content: [{ type: "text", text: formatRecallToolText(result, value.cwd || "") }],
        details: { outcome, safeToUse: true, workspace: result.workspace || value.cwd || "", notes: result.notes || [] },
      };
    },
  };
}
