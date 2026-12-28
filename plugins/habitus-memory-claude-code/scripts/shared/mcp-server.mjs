// GENERATED FROM plugins/memory-plugin-shared/lib. DO NOT EDIT.
// 零依赖薄 stdio MCP Server（JSON-RPC 2.0）：
// 向 Claude Code / Codex / ZCode / OpenCode / DSH 及任何支持 stdio MCP 的开源 Agent 暴露只读工具 habitus_recall_workspace。
// - 工具入参严格只开放 { query }，绝不接受模型传入 cwd；
// - 工作区根按宿主可信来源确定：优先单个 MCP roots/list 根目录（多根时 fail-closed 报 ambiguous_workspace_roots）；
//   客户端不支持 roots 时默认 Fail-Closed（绝不静默回落到可能串仓的长驻进程启动目录），仅当显式传入
//   --trust-process-cwd / --cwd 或设置 HABITUS_MCP_TRUST_PROCESS_CWD=1 时才允许使用进程 cwd。

import { fileURLToPath } from "node:url";
import { loadPluginConfig } from "./config.mjs";
import {
  RECALL_WORKSPACE_DESCRIPTION,
  RECALL_WORKSPACE_PARAMETERS,
  RECALL_WORKSPACE_TOOL,
  executeRecallWorkspace,
  formatRecallToolText,
  normalizeStrictCwd,
  renderRecallDegraded,
} from "./recall-workspace.mjs";

const DEFAULT_PROTOCOL_VERSION = "2025-03-26";
const SERVER_INFO = Object.freeze({ name: "habitus-memory", version: "0.1.0" });
const ROOTS_TIMEOUT_MS = 2_000;
const MAX_FRAME_BYTES = 4 * 1024 * 1024;

function parseRootUri(uri) {
  if (!normalizeStrictCwd(uri)) return null;
  if (!uri.startsWith("file://") || uri.includes("?") || uri.includes("#")) return null;
  try {
    const parsed = new URL(uri);
    if (parsed.protocol !== "file:") return null;
    return normalizeStrictCwd(fileURLToPath(parsed));
  } catch { return null; }
}

export function createMcpHandler({
  config,
  service,
  env = process.env,
  cwd = () => process.cwd(),
  trustProcessCwd = false,
  requestClient = null,
} = {}) {
  let clientSupportsRoots = false;
  let clientRootsListChanged = false;
  let cachedRoots = null;
  let cachedGeneration = -1;
  let rootsGeneration = 0;

  function invalidateRoots() {
    rootsGeneration += 1;
    cachedRoots = null;
    cachedGeneration = -1;
  }

  async function resolveWorkspaceCwd() {
    if (clientSupportsRoots) {
      if (typeof requestClient !== "function") {
        return {
          ok: false,
          reason: "roots_unavailable",
          detail: "MCP client advertised roots capability but requestClient is unavailable",
        };
      }
      for (let attempt = 0; attempt < 2; attempt += 1) {
        if (clientRootsListChanged && cachedRoots !== null && cachedGeneration === rootsGeneration) {
          return { ...cachedRoots, generation: cachedGeneration };
        }
        const generation = rootsGeneration;
        let response;
        try {
          response = await requestClient("roots/list", {}, ROOTS_TIMEOUT_MS);
        } catch (error) {
          if (generation !== rootsGeneration) continue;
          return { ok: false, reason: "roots_list_failed", detail: error?.message || String(error) };
        }
        if (generation !== rootsGeneration) continue;
        const list = Array.isArray(response?.roots) ? response.roots : null;
        let outcome;
        if (!list || list.length === 0) {
          outcome = { ok: false, reason: "empty_workspace_roots", detail: "MCP client returned no workspace roots" };
        } else if (list.length > 1) {
          outcome = { ok: false, reason: "ambiguous_workspace_roots", detail: `${list.length} MCP roots active` };
        } else {
          const parsed = parseRootUri(list[0]?.uri);
          outcome = parsed
            ? { ok: true, cwd: parsed }
            : { ok: false, reason: "unsupported_workspace_root", detail: `unsupported root URI: ${String(list[0]?.uri || "")}` };
        }
        if (generation !== rootsGeneration) continue;
        if (clientRootsListChanged) {
          cachedRoots = outcome;
          cachedGeneration = generation;
        }
        return { ...outcome, generation };
      }
      return { ok: false, reason: "roots_changed_in_flight", detail: "MCP workspace roots changed repeatedly" };
    }
    if (!trustProcessCwd) {
      return { ok: false, reason: "missing_workspace_scope", detail: "process cwd disabled for singleton MCP host" };
    }
    const raw = typeof cwd === "function" ? cwd() : cwd;
    const valid = normalizeStrictCwd(raw);
    if (!valid) return { ok: false, reason: "missing_cwd" };
    return { ok: true, cwd: valid, generation: null };
  }

  return {
    invalidateRoots,
    async handleMessage(message) {
      if (!message || typeof message !== "object" || Array.isArray(message)) {
        return { jsonrpc: "2.0", id: null, error: { code: -32600, message: "Invalid Request" } };
      }
      const { jsonrpc, id, method, params } = message;
      const isNotification = id === undefined;
      if (jsonrpc !== "2.0" || typeof method !== "string" || !method) {
        return { jsonrpc: "2.0", id: isNotification ? null : id, error: { code: -32600, message: "Invalid Request" } };
      }
      if (isNotification && (method === "notifications/initialized" || method === "notifications/cancelled")) {
        return null;
      }
      if (isNotification && method === "notifications/roots/list_changed") {
        invalidateRoots();
        return null;
      }
      if (isNotification) return null;

      if (method === "initialize") {
        clientSupportsRoots = Boolean(params?.capabilities?.roots);
        clientRootsListChanged = params?.capabilities?.roots?.listChanged === true;
        invalidateRoots();
        const protocolVersion = typeof params?.protocolVersion === "string" && params.protocolVersion.trim()
          ? params.protocolVersion.trim()
          : DEFAULT_PROTOCOL_VERSION;
        return {
          jsonrpc: "2.0",
          id,
          result: {
            protocolVersion,
            capabilities: { tools: {} },
            serverInfo: SERVER_INFO,
          },
        };
      }
      if (method === "ping") {
        return { jsonrpc: "2.0", id, result: {} };
      }
      if (method === "tools/list") {
        return {
          jsonrpc: "2.0",
          id,
          result: {
            tools: [{
              name: RECALL_WORKSPACE_TOOL,
              description: RECALL_WORKSPACE_DESCRIPTION,
              inputSchema: RECALL_WORKSPACE_PARAMETERS,
              annotations: {
                readOnlyHint: true,
                destructiveHint: false,
                idempotentHint: true,
                openWorldHint: false,
              },
            }],
          },
        };
      }
      if (method === "tools/call") {
        const toolName = params?.name;
        if (toolName !== RECALL_WORKSPACE_TOOL) {
          return { jsonrpc: "2.0", id, error: { code: -32602, message: `Unknown tool: ${String(toolName || "")}` } };
        }
        const args = params?.arguments;
        if (!args || typeof args !== "object" || Array.isArray(args)) {
          return {
            jsonrpc: "2.0",
            id,
            result: { content: [{ type: "text", text: renderRecallDegraded("empty_query") }], isError: false },
          };
        }
        const query = typeof args.query === "string" ? args.query.trim() : "";
        if (!query) {
          return {
            jsonrpc: "2.0",
            id,
            result: { content: [{ type: "text", text: renderRecallDegraded("empty_query") }], isError: false },
          };
        }
        const scope = await resolveWorkspaceCwd();
        if (!scope.ok) {
          return {
            jsonrpc: "2.0",
            id,
            result: {
              content: [{ type: "text", text: renderRecallDegraded(scope.reason, scope.detail) }],
              isError: false,
            },
          };
        }
        let resolvedConfig = config;
        if (!resolvedConfig) {
          try { resolvedConfig = loadPluginConfig(env); }
          catch (error) {
            return {
              jsonrpc: "2.0",
              id,
              result: {
                content: [{ type: "text", text: renderRecallDegraded("config_unavailable", error?.message || String(error)) }],
                isError: false,
              },
            };
          }
        }
        if (resolvedConfig.enabled === false) {
          return {
            jsonrpc: "2.0",
            id,
            result: { content: [{ type: "text", text: renderRecallDegraded("plugin_disabled") }], isError: false },
          };
        }
        let recall;
        try {
          recall = await executeRecallWorkspace(
            resolvedConfig,
            { query, cwd: scope.cwd, state: null, includeProfile: false, scopeMode: "strict_workspace" },
            { service },
          );
        } catch (error) {
          recall = {
            ok: false,
            outcome: "degraded",
            safeToUse: false,
            reason: "recall_error",
            detail: error?.message || String(error),
          };
        }
        if (scope.generation != null) {
          if (clientRootsListChanged) {
            if (rootsGeneration !== scope.generation) {
              return {
                jsonrpc: "2.0",
                id,
                result: {
                  content: [{
                    type: "text",
                    text: renderRecallDegraded("workspace_roots_changed", "MCP workspace roots changed during recall"),
                  }],
                  isError: false,
                },
              };
            }
          } else {
            const afterScope = await resolveWorkspaceCwd();
            if (!afterScope.ok || afterScope.cwd !== scope.cwd) {
              return {
                jsonrpc: "2.0",
                id,
                result: {
                  content: [{
                    type: "text",
                    text: renderRecallDegraded("workspace_roots_changed", "MCP workspace roots changed during recall"),
                  }],
                  isError: false,
                },
              };
            }
          }
        }
        return {
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: formatRecallToolText(recall, scope.cwd) }],
            isError: false,
          },
        };
      }
      return { jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } };
    },
  };
}

export function startMcpServer({
  stdin = process.stdin,
  stdout = process.stdout,
  config = null,
  service = undefined,
  env = process.env,
  cwd = () => process.cwd(),
  trustProcessCwd = false,
} = {}) {
  let framing = "ndjson";
  let nextOutgoingId = 1;
  const pendingOutgoing = new Map();
  stdout.on?.("error", () => {});

  function writeMessage(payload) {
    const json = JSON.stringify(payload);
    try {
      if (framing === "lsp") {
        const length = Buffer.byteLength(json, "utf8");
        stdout.write(`Content-Length: ${length}\r\n\r\n${json}`);
      } else {
        stdout.write(`${json}\n`);
      }
    } catch { /* 对端已关闭 stdout 时静默退出，不抛未捕获 EPIPE */ }
  }

  function requestClient(method, params, timeoutMs = ROOTS_TIMEOUT_MS) {
    return new Promise((resolve, reject) => {
      const id = `habitus-srv-${nextOutgoingId++}`;
      const timer = setTimeout(() => {
        pendingOutgoing.delete(id);
        reject(new Error(`client request timed out: ${method}`));
      }, timeoutMs);
      pendingOutgoing.set(id, { resolve, reject, timer });
      writeMessage({ jsonrpc: "2.0", id, method, params });
    });
  }

  const handler = createMcpHandler({ config, service, env, cwd, trustProcessCwd, requestClient });

  async function dispatchMessage(message) {
    const response = await handler.handleMessage(message);
    if (response != null) writeMessage(response);
  }

  let buffer = Buffer.alloc(0);
  let active = Promise.resolve();

  function enqueue(rawJson) {
    let message;
    try {
      message = JSON.parse(rawJson);
    } catch {
      active = active.then(() => {
        writeMessage({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Parse error" } });
      }).catch(() => {});
      return;
    }
    // 1) 合法 JSON-RPC 2.0 的 roots 变更通知（无 id）既立刻递增代际作废在途 roots/list 与召回，
    //    也在 active 队列按 FIFO 位置再作废一次，确保前后请求都不会复用旧缓存；带 id 或非 2.0 交给 handleMessage 报错
    if (
      message && typeof message === "object" && !Array.isArray(message)
      && message.jsonrpc === "2.0"
      && message.id === undefined
      && message.method === "notifications/roots/list_changed"
    ) {
      handler.invalidateRoots();
      active = active.then(() => { handler.invalidateRoots(); }).catch(() => {});
      return;
    }
    // 2) 客户端对服务端主动请求（如 roots/list）的合法 JSON-RPC 2.0 响应绕过 active 立刻兑现，避免死锁；
    //    要求 result 与 error 严格互斥且 error 须为非 null 对象，非 2.0 或非法报文照常交给 handleMessage 回 -32600
    const isObject = message && typeof message === "object" && !Array.isArray(message);
    const hasResult = isObject && Object.prototype.hasOwnProperty.call(message, "result");
    const hasError = isObject && Object.prototype.hasOwnProperty.call(message, "error");
    const validError = !hasError || (message.error !== null && typeof message.error === "object" && !Array.isArray(message.error));
    if (
      isObject
      && message.jsonrpc === "2.0"
      && message.method === undefined && message.id !== undefined
      && hasResult !== hasError
      && validError
    ) {
      const pending = pendingOutgoing.get(message.id);
      if (pending) {
        clearTimeout(pending.timer);
        pendingOutgoing.delete(message.id);
        if (hasError) pending.reject(new Error(message.error.message || "client error"));
        else pending.resolve(message.result);
      }
      return;
    }
    active = active.then(() => dispatchMessage(message)).catch(() => {});
  }

  function drainBuffer() {
    while (buffer.length > 0) {
      // 跳过帧间空行
      let start = 0;
      while (start < buffer.length && (buffer[start] === 0x0d || buffer[start] === 0x0a)) start += 1;
      if (start > 0) buffer = buffer.subarray(start);
      if (buffer.length === 0) break;

      const head = buffer.subarray(0, Math.min(buffer.length, 32)).toString("ascii");
      if (/^(?:content-length|content-type):/i.test(head)) {
        framing = "lsp";
        const headerEnd = buffer.indexOf("\r\n\r\n");
        if (headerEnd < 0) {
          if (buffer.length > 8192) {
            buffer = Buffer.alloc(0);
            writeMessage({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Header too large" } });
          }
          break;
        }
        const headerText = buffer.subarray(0, headerEnd).toString("ascii");
        const match = headerText.match(/content-length:\s*(\d+)/i);
        const contentLength = match ? Number.parseInt(match[1], 10) : -1;
        if (!Number.isSafeInteger(contentLength) || contentLength < 0 || contentLength > MAX_FRAME_BYTES) {
          buffer = buffer.subarray(headerEnd + 4);
          writeMessage({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Invalid Content-Length" } });
          continue;
        }
        const bodyStart = headerEnd + 4;
        if (buffer.length < bodyStart + contentLength) break;
        const raw = buffer.subarray(bodyStart, bodyStart + contentLength).toString("utf8");
        buffer = buffer.subarray(bodyStart + contentLength);
        enqueue(raw);
        continue;
      }

      const newline = buffer.indexOf(0x0a);
      if (newline < 0) {
        if (buffer.length > MAX_FRAME_BYTES) {
          buffer = Buffer.alloc(0);
          writeMessage({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Message too large" } });
        }
        break;
      }
      const line = buffer.subarray(0, newline).toString("utf8").trim();
      buffer = buffer.subarray(newline + 1);
      if (line) enqueue(line);
    }
  }

  return new Promise((resolve) => {
    stdin.on("data", (chunk) => {
      buffer = Buffer.concat([buffer, Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, "utf8")]);
      drainBuffer();
    });
    const finish = () => {
      for (const pending of pendingOutgoing.values()) {
        clearTimeout(pending.timer);
        pending.reject(new Error("stdin closed"));
      }
      pendingOutgoing.clear();
      const tail = buffer.toString("utf8").trim();
      if (tail && !/^content-length:/i.test(tail)) enqueue(tail);
      buffer = Buffer.alloc(0);
      active.finally(() => resolve());
    };
    stdin.once("end", finish);
    stdin.once("close", finish);
  });
}

export function parseMcpCliArgs(argv = [], env = process.env) {
  let cwd = null;
  const envRaw = env.HABITUS_MCP_TRUST_PROCESS_CWD;
  let trustProcessCwd = envRaw === "1";
  let explicitFlag = envRaw === "0" || envRaw === "1";
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];
    if (arg === "--cwd") {
      cwd = argv[++index];
      if (!cwd || cwd.startsWith("--")) throw new Error("--cwd requires a directory");
      if (!explicitFlag) trustProcessCwd = true;
    } else if (arg === "--trust-process-cwd") {
      trustProcessCwd = true;
      explicitFlag = true;
    } else if (arg === "--no-trust-process-cwd") {
      trustProcessCwd = false;
      explicitFlag = true;
    } else {
      throw new Error(`unknown argument: ${arg}`);
    }
  }
  return { cwd, trustProcessCwd };
}

export async function runMcpServerCli(argv = process.argv.slice(2), { env = process.env, stdin = process.stdin, stdout = process.stdout } = {}) {
  const { cwd, trustProcessCwd } = parseMcpCliArgs(argv, env);
  let config = null;
  try { config = loadPluginConfig(env); } catch { /* 延迟到 tools/call 报 degraded，不把宿主 MCP 握手直接打挂 */ }
  await startMcpServer({
    stdin,
    stdout,
    config,
    env,
    cwd: () => cwd || process.cwd(),
    trustProcessCwd,
  });
}
