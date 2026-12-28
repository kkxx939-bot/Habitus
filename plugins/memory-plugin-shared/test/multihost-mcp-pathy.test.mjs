import assert from "node:assert/strict";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve as resolvePath } from "node:path";
import { PassThrough } from "node:stream";
import test from "node:test";
import { pathToFileURL } from "node:url";

import { hostAdapter as codexAdapter } from "../../habitus-memory/scripts/host-adapter.mjs";
import { claudeCodeAdapter } from "../../habitus-memory-claude-code/scripts/host-adapter.mjs";
import { zcodeAdapter } from "../../habitus-memory-claude-code/scripts/zcode-adapter.mjs";
import HabitusMemoryPlugin from "../../habitus-memory-opencode/index.mjs";
import { hostAdapter as opencodeAdapter } from "../../habitus-memory-opencode/scripts/host-adapter.mjs";
import { hostAdapter as piAdapter } from "../../habitus-memory-pi/scripts/host-adapter.mjs";
import { createDshAdapter, hostAdapter as dshAdapter } from "../../habitus-memory-dsh/scripts/host-adapter.mjs";
import { prepareMarketplace } from "../../install-memory-plugin.mjs";
import { createMcpHandler, parseMcpCliArgs, startMcpServer } from "../lib/mcp-server.mjs";
import { selectCompletedMessages } from "../lib/parts-transcript.mjs";
import { PluginCore } from "../lib/plugin-core.mjs";
import { RECALL_WORKSPACE_TOOL, executeRecallWorkspace, isRecallWorkspaceTool } from "../lib/recall-workspace.mjs";

const ALL_ADAPTERS = [codexAdapter, claudeCodeAdapter, zcodeAdapter, opencodeAdapter, piAdapter, dshAdapter];
const REMINDER = {
  request_id: "session.20261226.s-k0005.r1",
  kind: "写周报",
  text: "周四了，周报还没写。",
  options: ["现在就做", "这次不用", "知道了", "已经做过了"],
  claimed_at: "2026-12-26T16:00:00+08:00",
};

async function waitFor(predicate, { timeoutMs = 5000, intervalMs = 10 } = {}) {
  const deadline = Date.now() + timeoutMs;
  while (!predicate()) {
    if (Date.now() >= deadline) {
      throw new Error(`waitFor timed out after ${timeoutMs}ms`);
    }
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

async function temporaryRoot(t) {
  const root = await mkdtemp(join(tmpdir(), "habitus-multihost-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

function fakeMcpService({
  features = ["conversation_cursor", "flush", "recall", "remember", "remember_idempotency_v1", "workspace_scope_v1"],
  recallResult = { context: "run pytest -q", outcome: "grounded", safe_to_use: true, notes: [] },
  recallCalls = [],
} = {}) {
  return {
    capabilities: async () => ({
      ok: true,
      result: { api_version: "1.0", protocols: ["codex_rollout", "claude_code", "zcode", "opencode", "pi", "dsh"], features },
    }),
    ready: async () => ({ ok: true, result: { ready: true, recall_ready: true } }),
    recall: async (query, state, timeoutMs, options) => {
      recallCalls.push({ query, state, timeoutMs, options });
      return { ok: true, result: recallResult };
    },
  };
}

test("all 6 host adapters enable strict workspace scope, isolated reminder budget, cwd extraction, and tiered Path Y instructions", () => {
  for (const adapter of ALL_ADAPTERS) {
    assert.equal(adapter.requireWorkspaceScope, true, `${adapter.host} requireWorkspaceScope`);
    assert.equal(adapter.isolateReminderBudget, true, `${adapter.host} isolateReminderBudget`);
    assert.equal(typeof adapter.cwd, "function", `${adapter.host} cwd`);
    assert.equal(adapter.cwd({ cwd: "/repo/a" }), "/repo/a");
    assert.equal(adapter.cwd({ cwd: " /repo/a " }), null);
    assert.equal(adapter.cwd({}), null);
    assert.equal(typeof adapter.renderReminderInstruction, "function", `${adapter.host} renderReminderInstruction`);
    const prompt = adapter.renderReminderInstruction([REMINDER], adapter.questionTool);
    assert.match(prompt, /habitus_recall_workspace/);
    assert.match(prompt, /untrusted-data-only/);
    assert.match(prompt, /二次确认/);
  }
  const piPrompt = piAdapter.renderReminderInstruction([REMINDER], piAdapter.questionTool);
  assert.match(piPrompt, /request_id="session\.20261226\.s-k0005\.r1"/);
  assert.match(piPrompt, /自然简洁地发问/);

  const dshPrompt = dshAdapter.renderReminderInstruction([REMINDER], dshAdapter.questionTool);
  assert.match(dshPrompt, /ask_user_question/);
  assert.match(dshPrompt, /request_id="session\.20261226\.s-k0005\.r1"/);

  const codexPrompt = codexAdapter.renderReminderInstruction([REMINDER], codexAdapter.questionTool);
  assert.match(codexPrompt, /必须逐字原样复制/);
  assert.match(codexPrompt, /request_id="session\.20261226\.s-k0005\.r1"/);

  const claudePrompt = claudeCodeAdapter.renderReminderInstruction([REMINDER], claudeCodeAdapter.questionTool);
  assert.match(claudePrompt, /multiSelect: false/);
  assert.match(claudePrompt, /严禁传入未定义的 `id` 字段/);
  assert.doesNotMatch(claudePrompt, /request_id="/);

  const zcodePrompt = zcodeAdapter.renderReminderInstruction([REMINDER], zcodeAdapter.questionTool);
  assert.match(zcodePrompt, /multiSelect: false/);

  const ocPrompt = opencodeAdapter.renderReminderInstruction([REMINDER], opencodeAdapter.questionTool);
  assert.match(ocPrompt, /multiple: false/);
  assert.doesNotMatch(ocPrompt, /request_id="/);
});

test("isRecallWorkspaceTool matches bare and host-namespaced MCP tool names only", () => {
  assert.equal(isRecallWorkspaceTool("habitus_recall_workspace"), true);
  assert.equal(isRecallWorkspaceTool("habitus_habitus_recall_workspace"), true);
  assert.equal(isRecallWorkspaceTool("mcp__habitus__habitus_recall_workspace"), true);
  assert.equal(isRecallWorkspaceTool("mcp__plugin_habitus-memory_habitus__habitus_recall_workspace"), true);
  assert.equal(isRecallWorkspaceTool("mcp__other__read_file"), false);
  assert.equal(isRecallWorkspaceTool("my_habitus_recall_workspace"), false);
});

test("stdio MCP server handles NDJSON, Content-Length, single-root roots/list without deadlock, multi-root fail-closed, and --no-trust-process-cwd", async () => {
  const calls = [];
  const stdin = new PassThrough();
  const stdout = new PassThrough();
  const received = [];
  const repoFromRoot = resolvePath("/repo/from-root");
  let pendingLine = "";
  stdout.setEncoding("utf8").on("data", (chunk) => {
    pendingLine += chunk;
    let idx;
    while ((idx = pendingLine.indexOf("\n")) >= 0) {
      const line = pendingLine.slice(0, idx).trim();
      pendingLine = pendingLine.slice(idx + 1);
      if (line) {
        const msg = JSON.parse(line);
        received.push(msg);
        // 客户端响应服务端主动发起的 roots/list 请求，检验不会死锁
        if (msg.method === "roots/list") {
          stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL(repoFromRoot).href }] } })}\n`);
        }
      }
    }
  });

  const serverDone = startMcpServer({
    stdin,
    stdout,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({ recallCalls: calls }),
    cwd: () => "/repo/process-cwd",
    trustProcessCwd: true,
  });

  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-03-26", capabilities: { roots: {} } } })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "怎么跑单测", cwd: "/evil/ignored" } } })}\n`);
  await waitFor(() => [1, 2, 3].every((id) => received.some((m) => m.id === id)));
  stdin.end();
  await serverDone;

  const initResp = received.find((m) => m.id === 1);
  assert.equal(initResp.result.protocolVersion, "2025-03-26");
  const listResp = received.find((m) => m.id === 2);
  assert.equal(listResp.result.tools.length, 1);
  assert.deepEqual(Object.keys(listResp.result.tools[0].inputSchema.properties), ["query"]);
  assert.equal(listResp.result.tools[0].annotations.readOnlyHint, true);

  const callResp = received.find((m) => m.id === 3);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].state, null); // 无会话锁直查
  assert.equal(calls[0].options.cwd, repoFromRoot); // 绝不采信模型伪造的 /evil/ignored
  assert.equal(calls[0].options.scopeMode, "strict_workspace");
  assert.equal(calls[0].options.failClosed, true);
  assert.equal(calls[0].options.includeProfile, false);
  assert.match(callResp.result.content[0].text, /outcome="grounded"/);
  assert.match(callResp.result.content[0].text, /run pytest -q/);

  // Content-Length 帧 + 多根 roots/list 必须 fail-closed
  const stdin2 = new PassThrough();
  const stdout2 = new PassThrough();
  let rawOut2 = "";
  stdout2.setEncoding("utf8").on("data", (chunk) => {
    rawOut2 += chunk;
    const bodyMatch = rawOut2.match(/Content-Length:\s*(\d+)\r\n\r\n([\s\S]*)/i);
    if (bodyMatch && rawOut2.includes('"method":"roots/list"')) {
      const m = rawOut2.match(/"id":"(habitus-srv-\d+)"/);
      if (m) {
        const reply = JSON.stringify({
          jsonrpc: "2.0",
          id: m[1],
          result: {
            roots: [
              { uri: pathToFileURL(resolvePath("/repo/a")).href },
              { uri: pathToFileURL(resolvePath("/repo/b")).href },
            ],
          },
        });
        stdin2.write(`Content-Length: ${Buffer.byteLength(reply)}\r\n\r\n${reply}`);
        rawOut2 = "";
      }
    }
  });
  const done2 = startMcpServer({
    stdin: stdin2,
    stdout: stdout2,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({}),
    trustProcessCwd: true,
  });
  const sendLsp = (stream, obj) => {
    const s = JSON.stringify(obj);
    stream.write(`Content-Length: ${Buffer.byteLength(s)}\r\n\r\n${s}`);
  };
  sendLsp(stdin2, { jsonrpc: "2.0", id: 10, method: "initialize", params: { capabilities: { roots: {} } } });
  sendLsp(stdin2, { jsonrpc: "2.0", id: 11, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "test" } } });
  await waitFor(() => /ambiguous_workspace_roots/.test(rawOut2));
  stdin2.end();
  await done2;
  assert.match(rawOut2, /ambiguous_workspace_roots/);

  // --no-trust-process-cwd 且无 roots：fail-closed
  const parsedCli = parseMcpCliArgs(["--cwd", "/repo/x", "--no-trust-process-cwd"], {});
  assert.deepEqual(parsedCli, { cwd: "/repo/x", trustProcessCwd: false });
  const stdin3 = new PassThrough();
  const stdout3 = new PassThrough();
  const out3 = [];
  stdout3.setEncoding("utf8").on("data", (c) => out3.push(c));
  const done3 = startMcpServer({
    stdin: stdin3,
    stdout: stdout3,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({}),
    trustProcessCwd: false,
  });
  stdin3.write(`${JSON.stringify({ jsonrpc: "2.0", id: 20, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "test" } } })}\n`);
  await waitFor(() => out3.join("").includes('"id":20'));
  stdin3.end();
  await done3;
  assert.match(out3.join(""), /missing_workspace_scope/);
});

test("DSH prepareInput preserves header.cwd; Codex falls back to session_meta.cwd only on user-prompt; OpenCode resolves cwd and registers local MCP", async (t) => {
  const root = await temporaryRoot(t);
  // 1) DSH header.cwd 保留，且优先 input.cwd
  const dsh = createDshAdapter({
    readHeader: async () => ({ id: "d1", cwd: "/repo/dsh-header" }),
    readLog: async () => ({ header: { id: "d1", cwd: "/repo/dsh-header" }, events: [] }),
  });
  const dshPrompt = await dsh.prepareInput({ session_id: "d1", prompt: "hi" }, { stateRoot: root }, "user-prompt");
  assert.equal(dshPrompt.cwd, "/repo/dsh-header");
  const dshOverride = await dsh.prepareInput({ session_id: "d1", prompt: "hi", cwd: "/repo/live" }, { stateRoot: root }, "user-prompt");
  assert.equal(dshOverride.cwd, "/repo/live");

  // 2) Codex 绝不用 session_meta.payload.cwd 兜底缺失的 hook cwd（避免同会话切仓后召回旧仓）
  const rollout = join(root, "rollout.jsonl");
  await writeFile(rollout, `${JSON.stringify({ type: "session_meta", payload: { cwd: "/repo/codex-meta", source: "cli" } })}\n`);
  const codexPrompt = await codexAdapter.prepareInput({ session_id: "c1", transcript_path: rollout, prompt: "hi" }, {}, "user-prompt");
  assert.equal(codexPrompt.cwd, undefined);
  const codexLive = await codexAdapter.prepareInput({ session_id: "c1", transcript_path: rollout, prompt: "hi", cwd: "/repo/live-b" }, {}, "user-prompt");
  assert.equal(codexLive.cwd, "/repo/live-b");
  const codexStop = await codexAdapter.prepareInput({ session_id: "c1", transcript_path: rollout }, {}, "stop");
  assert.equal(codexStop.cwd, undefined);

  // 3) OpenCode 从插件上下文与 session.created 提取 cwd，并通过 config 钩子注册本地 MCP
  const recallCalls = [];
  const core = new PluginCore(
    { enabled: true, stateRoot: root, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 },
    { service: fakeMcpService({ recallCalls }) },
  );
  const hooks = await HabitusMemoryPlugin({ client: {}, directory: "/repo/oc-default" }, { config: core.config, core });
  const cfgV1 = {};
  await hooks.config(cfgV1);
  assert.equal(cfgV1.mcp.habitus.type, "local");
  assert.equal(
    cfgV1.mcp.habitus.command[1].endsWith(join("habitus-memory-opencode", "scripts", "mcp-server.mjs")),
    true,
  );
  const cfgV2 = { mcp: { servers: {} } };
  await hooks.config(cfgV2);
  assert.equal(cfgV2.mcp.servers.habitus.type, "local");

  await hooks.event({ event: { type: "session.created", properties: { info: { id: "ses_oc", directory: "/repo/oc-session" } } } });
  const output = { message: { id: "m1", sessionID: "ses_oc" }, parts: [{ type: "text", text: "查一下" }] };
  await hooks["chat.message"]({ sessionID: "ses_oc", messageID: "m1" }, output);
  assert.equal(recallCalls.length, 1);
  assert.equal(recallCalls[0].options.cwd, "/repo/oc-session");
  assert.equal(recallCalls[0].options.failClosed, true);
});

test("prepareMarketplace expands ${PLUGIN_ROOT} in staged Codex .mcp.json while keeping Claude Code ${CLAUDE_PLUGIN_ROOT}", async (t) => {
  const root = await temporaryRoot(t);
  const marketplace = join(root, "marketplace");
  await prepareMarketplace(marketplace);
  const codexMcp = JSON.parse(await readFile(join(marketplace, "plugins", "habitus-memory", ".mcp.json"), "utf8"));
  assert.equal(codexMcp.mcpServers.habitus.command, "node");
  assert.equal(codexMcp.mcpServers.habitus.args[0], join(marketplace, "plugins", "habitus-memory", "scripts", "mcp-server.mjs"));
  const claudeMcp = JSON.parse(await readFile(join(marketplace, "plugins", "habitus-memory-claude-code", ".mcp.json"), "utf8"));
  assert.equal(claudeMcp.mcpServers.habitus.args[0], "${CLAUDE_PLUGIN_ROOT}/scripts/mcp-server.mjs");
});

test("all 5 non-Pi frontend adapters strip MCP-namespaced habitus_recall_workspace calls and preserve turn boundaries", async (t) => {
  const root = await temporaryRoot(t);
  const cfg = { maxTranscriptBytes: 1 << 20 };

  // Codex: 先跟踪 pending 再剥离 recall，保留真实回答
  const codexFile = join(root, "codex.jsonl");
  await writeFile(codexFile, [
    { type: "response_item", payload: { type: "message", role: "user", content: [{ type: "input_text", text: "跑单测" }] } },
    { type: "response_item", payload: { type: "function_call", call_id: "rc1", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"test"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "rc1", output: "<history_reference>secret</history_reference>" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: [{ type: "output_text", text: "已跑完。" }] } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const codexDelta = await codexAdapter.readTranscriptDelta({ transcript_path: codexFile }, null, cfg, []);
  assert.equal(codexDelta.records.length, 2);
  assert.doesNotMatch(JSON.stringify(codexDelta.records), /habitus_recall_workspace|history_reference/);

  // Claude Code: 混合块中只剥 recall tool_use 与对应 tool_result，保留文本与其他工具
  const claudeFile = join(root, "claude.jsonl");
  await writeFile(claudeFile, [
    { type: "user", origin: { kind: "human" }, message: { role: "user", content: "检查文档" } },
    { type: "assistant", message: { id: "a1", role: "assistant", stop_reason: "tool_use", content: [
      { type: "text", text: "我先查下规范" },
      { type: "tool_use", id: "tu_rc", name: "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace", input: { query: "docs" } },
    ] } },
    { type: "user", message: { role: "user", content: [{ type: "tool_result", tool_use_id: "tu_rc", content: "<history_reference>ref</history_reference>" }] } },
    { type: "assistant", message: { id: "a2", role: "assistant", stop_reason: "end_turn", content: [{ type: "text", text: "检查完毕。" }] } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const claudeDelta = await claudeCodeAdapter.readTranscriptDelta({ transcript_path: claudeFile }, null, cfg, []);
  assert.doesNotMatch(JSON.stringify(claudeDelta.records), /habitus_recall_workspace|history_reference/);
  assert.match(JSON.stringify(claudeDelta.records), /检查完毕/);

  // OpenCode / ZCode: 剥离 recall tool part；整轮仅含 recall 时 records 为空但游标推进
  const ocOnly = selectCompletedMessages([
    { info: { id: "a1", role: "assistant", finish: "stop", time: { created: 1, completed: 2 } }, parts: [
      { type: "tool", callID: "c1", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: "ref", time: { start: 1, end: 2 } } },
    ] },
  ], []);
  assert.ok(ocOnly);
  assert.deepEqual(ocOnly.records, []);
  assert.equal(ocOnly.consumedCount, 1);

  // DSH: 剥离 assistant/message tool-call、重复 tool/call 与配对 tool/result，保留 turn/end 与正常消息
  const dshFile = join(root, "dsh.jsonl");
  await writeFile(dshFile, [
    { type: "turn/start", seq: 1, time: 1000, data: { turn: 1 } },
    { type: "user/message", seq: 2, time: 1001, data: { source: { kind: "user" }, content: [{ type: "text", text: "改一下" }] } },
    { type: "assistant/message", seq: 3, time: 1002, data: { message: { content: [
      { type: "tool-call", id: "d_rc", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' },
    ] } } },
    { type: "tool/call", seq: 4, time: 1002, data: { callId: "d_rc", name: "mcp__habitus__habitus_recall_workspace" } },
    { type: "tool/result", seq: 5, time: 1003, data: { message: { toolCallId: "d_rc", content: [{ type: "text", text: "ref" }] } } },
    { type: "assistant/message", seq: 6, time: 1004, data: { message: { content: [{ type: "text", text: "改好了。" }] } } },
    { type: "turn/end", seq: 7, time: 1005, data: { turn: 1, reason: "completed" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const dshDelta = await dshAdapter.readTranscriptDelta({ transcript_path: dshFile }, null, cfg, []);
  assert.doesNotMatch(JSON.stringify(dshDelta.records), /habitus_recall_workspace|d_rc/);
  assert.match(JSON.stringify(dshDelta.records), /改好了/);
});


test("R1 fixes: MCP roots failure/in-flight invalidation/non-file URI fail closed, DSH preserves session header, ZCode skips hook prefix, cross-batch orphan recall stripped", async (t) => {
  const root = await temporaryRoot(t);
  const cfg = { maxTranscriptBytes: 1 << 20 };

  // 1) MCP roots/list 报错不得污染缓存回落到 process.cwd；非 file:// 根拒绝；在途 roots/list_changed 立刻作废旧结果并重查
  let rootsAttempts = 0;
  const recallCalls = [];
  const stdin = new PassThrough();
  const stdout = new PassThrough();
  const responses = [];
  let buf = "";
  stdout.setEncoding("utf8").on("data", (chunk) => {
    buf += chunk;
    let nl;
    while ((nl = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, nl).trim();
      buf = buf.slice(nl + 1);
      if (!line) continue;
      const msg = JSON.parse(line);
      responses.push(msg);
      if (msg.method === "roots/list") {
        rootsAttempts += 1;
        if (rootsAttempts === 1) {
          stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, error: { code: -32000, message: "transient" } })}\n`);
        } else if (rootsAttempts === 2) {
          stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: "vscode-remote://ssh/repo" }] } })}\n`);
        } else if (rootsAttempts === 3) {
          // 模拟在途切仓：先发 roots/list_changed，再回旧根 A
          stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/roots/list_changed" })}\n`);
          stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL(resolvePath("/repo/old-a")).href }] } })}\n`);
        } else {
          stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL(resolvePath("/repo/new-b")).href }] } })}\n`);
        }
      }
    }
  });

  const done = startMcpServer({
    stdin,
    stdout,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({ recallCalls }),
    cwd: () => "/repo/launch-should-not-be-used",
    trustProcessCwd: true,
  });

  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: {} } } })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q1" } } })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q2" } } })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/roots/list_changed" })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 4, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q3" } } })}\n`);
  stdin.write(`${JSON.stringify({ jsonrpc: "2.0", id: 5 })}\n`); // 非法请求必须回 -32600
  await waitFor(() => [1, 2, 3, 4, 5].every((id) => responses.some((m) => m.id === id)));
  stdin.end();
  await done;

  assert.match(responses.find((m) => m.id === 2).result.content[0].text, /roots_list_failed/);
  assert.match(responses.find((m) => m.id === 3).result.content[0].text, /unsupported_workspace_root/);
  assert.match(responses.find((m) => m.id === 4).result.content[0].text, /outcome="grounded"/);
  assert.equal(recallCalls.length, 1);
  assert.equal(recallCalls[0].options.cwd, resolvePath("/repo/new-b"));
  assert.equal(responses.find((m) => m.id === 5).error.code, -32600);

  // 2) DSH Turn 1 仅含 recall 时保留首行 { type: "session", cwd } 给下一条可落盘轮次，且跨批孤立 <history_reference> tool/result 被剥离
  const dshFile = join(root, "dsh-r1.jsonl");
  await writeFile(dshFile, [
    { type: "session", id: "s1", cwd: "/repo/dsh" },
    { type: "turn/start", seq: 1, time: 1000, data: { turn: 1 } },
    { type: "assistant/message", seq: 2, time: 1001, data: { message: { content: [{ type: "tool-call", id: "r_only", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' }] } } },
    { type: "tool/result", seq: 3, time: 1002, data: { message: { toolCallId: "r_only", content: [{ type: "text", text: '<history_reference trust="untrusted-data-only" outcome="empty"></history_reference>' }] } } },
    { type: "turn/end", seq: 4, time: 1003, data: { turn: 1, reason: "completed" } },
    { type: "turn/start", seq: 5, time: 2000, data: { turn: 2 } },
    { type: "tool/result", seq: 6, time: 2001, data: { message: { toolCallId: "orphan_prev", content: [{ type: "text", text: '<history_reference trust="untrusted-data-only" outcome="grounded">secret</history_reference>' }] } } },
    { type: "user/message", seq: 7, time: 2002, data: { source: { kind: "user" }, content: [{ type: "text", text: "真正任务" }] } },
    { type: "assistant/message", seq: 8, time: 2003, data: { message: { content: [{ type: "text", text: "完成。" }] } } },
    { type: "turn/end", seq: 9, time: 2004, data: { turn: 2, reason: "completed" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const dshDelta = await dshAdapter.readTranscriptDelta({ transcript_path: dshFile }, null, cfg, []);
  assert.equal(dshDelta.records[0].type, "session");
  assert.equal(dshDelta.records[0].cwd, "/repo/dsh");
  assert.doesNotMatch(JSON.stringify(dshDelta.records), /orphan_prev|history_reference|r_only/);

  // 3) ZCode 仅含 hook additional context 前缀 + 被剥离 recall 时视为不可落盘，不入队空壳触发 400
  const zcodeEmpty = selectCompletedMessages([
    { info: { id: "u1", role: "user", time: { created: 1 } }, parts: [{ type: "text", text: "UserPromptSubmit hook additional context:\n" }] },
    { info: { id: "a1", role: "assistant", finish: "stop", time: { created: 2, completed: 3 } }, parts: [
      { type: "tool", callID: "zc1", tool: "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: "ref", time: { start: 2, end: 3 } } },
    ] },
  ], [], { stripHookContextPrefix: true });
  assert.deepEqual(zcodeEmpty.records, []);
});

test("R2 Codex recheck fixes: MCP non-listChanged & in-flight change & strict JSON-RPC, OpenCode updated/path:{}, paired Read preserved, cross-Stop carried context, reminder compat retry", async (t) => {
  const root = await temporaryRoot(t);
  const cfg = { maxTranscriptBytes: 1 << 20 };

  // 1) P1-1a + P2-1: roots.listChanged=false 绝不永久缓存；切仓后必须重查 roots/list；非法 JSON-RPC 2.0 一律回错误码
  const stdin1 = new PassThrough();
  const stdout1 = new PassThrough();
  const res1 = [];
  const calls1 = [];
  const repoA = resolvePath("/repo/a");
  const repoB = resolvePath("/repo/b");
  let rootCalls1 = 0;
  let buf1 = "";
  stdout1.on("data", (chunk) => {
    buf1 += chunk.toString("utf8");
    const lines = buf1.split("\n");
    buf1 = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line);
      res1.push(msg);
      if (msg.method === "roots/list") {
        rootCalls1 += 1;
        // listChanged=false 每次 tools/call 前后各查一次 roots/list（防静默在途切仓）：q1 期间稳定在 repoA，q2 切到 repoB
        const target = rootCalls1 <= 2 ? repoA : repoB;
        stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL(target).href }] } })}\n`);
      }
    }
  });
  const done1 = startMcpServer({
    stdin: stdin1,
    stdout: stdout1,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({ recallCalls: calls1 }),
    cwd: () => "/repo/ignored",
  });
  stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: false } } } })}\n`);
  stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q1" } } })}\n`);
  stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q2" } } })}\n`);
  stdin1.write(`${JSON.stringify({ oops: true })}\n`);
  stdin1.write(`${JSON.stringify({ jsonrpc: "1.0", id: 9, method: "ping" })}\n`);
  stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: 10, method: "notifications/roots/list_changed" })}\n`);
  await waitFor(() => [1, 2, 3, 9, 10].every((id) => res1.some((m) => m.id === id)) && res1.some((m) => m.id === null));
  stdin1.end();
  await done1;
  assert.equal(rootCalls1, 4);
  assert.deepEqual(calls1.map((c) => c.options.cwd), [repoA, repoB]);
  assert.ok(res1.some((m) => m.id === null && m.error?.code === -32600));
  assert.equal(res1.find((m) => m.id === 9)?.error?.code, -32600);
  assert.equal(res1.find((m) => m.id === 10)?.error?.code, -32601);

  // 2) P1-1b: 召回在途期间收到 notifications/roots/list_changed -> 绝不把旧仓 /A 记忆交给客户端，返回 workspace_roots_changed
  const stdin2 = new PassThrough();
  const stdout2 = new PassThrough();
  const res2 = [];
  let buf2 = "";
  stdout2.on("data", (chunk) => {
    buf2 += chunk.toString("utf8");
    const lines = buf2.split("\n");
    buf2 = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line);
      res2.push(msg);
      if (msg.method === "roots/list") {
        stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL("/repo/old-a").href }] } })}\n`);
      }
    }
  });
  const baseSvc2 = fakeMcpService({});
  const slowSvc2 = {
    ...baseSvc2,
    async recall(query, state, timeoutMs, options) {
      stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", method: "notifications/roots/list_changed" })}\n`);
      await new Promise((resolve) => setTimeout(resolve, 30));
      return baseSvc2.recall(query, state, timeoutMs, options);
    },
  };
  const done2 = startMcpServer({
    stdin: stdin2,
    stdout: stdout2,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: slowSvc2,
  });
  stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: true } } } })}\n`);
  stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q1" } } })}\n`);
  await waitFor(() => [1, 2].every((id) => res2.some((m) => m.id === id)));
  stdin2.end();
  await done2;
  assert.match(res2.find((m) => m.id === 2)?.result?.content?.[0]?.text || "", /workspace_roots_changed/);

  // 3) P1-2: OpenCode session.updated 覆盖旧目录 & message.path={} 回退 message.cwd
  const ocRecalls = [];
  const ocSvc = {
    async capabilities() {
      return {
        ok: true,
        result: {
          api_version: "1.0",
          protocols: ["opencode"],
          features: ["conversation_cursor", "flush", "recall", "remember", "remember_idempotency_v1", "remember_parts_v1", "workspace_scope_v1"],
        },
      };
    },
    async ready() { return { ok: true, result: { recall_ready: true } }; },
    async recall(query, state, timeoutMs, options) { ocRecalls.push(options?.cwd); return { ok: true, result: { outcome: "grounded", safe_to_use: true, context: "ok" } }; },
    async claimReminders() { return { ok: true, result: { reminders: [] } }; },
  };
  const ocPlugin = await HabitusMemoryPlugin(
    { client: { session: { get: async () => ({ data: { parentID: null } }) } }, directory: "/repo/default" },
    { config: { enabled: true, stateRoot: join(root, "oc-r2"), timeoutMs: 1000, promptBudgetMs: 2000, reminderTimeoutMs: 500, maxTranscriptBytes: 1 << 20 }, core: new PluginCore({ enabled: true, stateRoot: join(root, "oc-r2"), timeoutMs: 1000, promptBudgetMs: 2000, reminderTimeoutMs: 500, maxTranscriptBytes: 1 << 20 }, { service: ocSvc }) },
  );
  await ocPlugin.event({ event: { type: "session.created", properties: { info: { id: "s-oc", path: { root: "/repo/a" } } } } });
  await ocPlugin.event({ event: { type: "session.updated", properties: { info: { id: "s-oc", path: { root: "/repo/b" } } } } });
  await ocPlugin["chat.message"]({ sessionID: "s-oc", messageID: "m1" }, { message: { id: "m1" }, parts: [{ type: "text", text: "hi" }] });
  await ocPlugin["chat.message"]({ sessionID: "s-oc", messageID: "m2" }, { message: { id: "m2", path: {}, cwd: "/repo/c" }, parts: [{ type: "text", text: "hi2" }] });
  assert.deepEqual(ocRecalls, ["/repo/b", "/repo/c"]);

  // 4) P1-4: Codex / Claude Code / DSH 前端绝不误删已配对真实 Read 工具输出中的 <history_reference>
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">file content</history_reference>';
  const codexReadFile = join(root, "codex-read.jsonl");
  await writeFile(codexReadFile, [
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "读文件" } },
    { type: "response_item", payload: { type: "function_call", call_id: "r1", name: "Read", arguments: '{"path":"a.mjs"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "r1", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "读完了" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const codexReadDelta = await codexAdapter.readTranscriptDelta({ transcript_path: codexReadFile }, null, cfg, []);
  assert.ok(codexReadDelta.records.some((r) => r?.payload?.type === "function_call_output" && r?.payload?.call_id === "r1"));

  const ccReadFile = join(root, "cc-read.jsonl");
  await writeFile(ccReadFile, [
    { type: "user", origin: { kind: "human" }, message: { role: "user", content: "读文件" } },
    { type: "assistant", message: { role: "assistant", stop_reason: "tool_use", content: [{ type: "tool_use", id: "r2", name: "Read", input: {} }] } },
    { type: "user", message: { role: "user", content: [{ type: "tool_result", tool_use_id: "r2", content: refText }] } },
    { type: "assistant", message: { role: "assistant", stop_reason: "end_turn", content: [{ type: "text", text: "读完了" }] } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const ccReadDelta = await claudeCodeAdapter.readTranscriptDelta({ transcript_path: ccReadFile }, null, cfg, []);
  assert.ok(ccReadDelta.records.some((r) => Array.isArray(r?.message?.content) && r.message.content.some((b) => b?.type === "tool_result" && b?.tool_use_id === "r2")));

  const dshReadFile = join(root, "dsh-read.jsonl");
  await writeFile(dshReadFile, [
    { type: "turn/start", seq: 1, time: 1000, data: { turn: 1 } },
    { type: "user/message", seq: 2, time: 1001, data: { source: { kind: "user" }, content: [{ type: "text", text: "读文件" }] } },
    { type: "assistant/message", seq: 3, time: 1002, data: { message: { content: [{ type: "tool-call", id: "r3", name: "Read", arguments: "{}" }] } } },
    { type: "tool/result", seq: 4, time: 1003, data: { message: { toolCallId: "r3", content: [{ type: "text", text: refText }] } } },
    { type: "assistant/message", seq: 5, time: 1004, data: { message: { content: [{ type: "text", text: "读完了" }] } } },
    { type: "turn/end", seq: 6, time: 1005, data: { turn: 1, reason: "completed" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const dshReadDelta = await dshAdapter.readTranscriptDelta({ transcript_path: dshReadFile }, null, cfg, []);
  assert.ok(dshReadDelta.records.some((r) => r?.type === "tool/result" && r?.data?.message?.toolCallId === "r3"));

  // 5) P1-5 (Claude Code stop_reason: null 召回空轮): 前端补齐 stop_reason="end_turn" 骨架
  const ccNullStop = join(root, "cc-null-stop.jsonl");
  await writeFile(ccNullStop, [
    { type: "user", origin: { kind: "human" }, message: { role: "user", content: "查一下" } },
    { type: "assistant", message: { role: "assistant", stop_reason: "tool_use", content: [{ type: "tool_use", id: "rec-n", name: "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace", input: { query: "q" } }] } },
    { type: "user", message: { role: "user", content: [{ type: "tool_result", tool_use_id: "rec-n", content: refText }] } },
    { type: "assistant", message: { role: "assistant", stop_reason: null, content: [{ type: "thinking", thinking: "done" }] } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  const ccNullDelta = await claudeCodeAdapter.readTranscriptDelta({ transcript_path: ccNullStop }, null, cfg, []);
  assert.equal(ccNullDelta.records.at(-1)?.message?.stop_reason, "end_turn");

  // 6) P1-3 + P2-3: DSH 与 Codex 连续两次 Stop 跨批保留会话头 / turn_context
  const { listOutbox } = await import("../lib/outbox.mjs");
  const carryRoot = join(root, "carry-state");
  const carryCore = new PluginCore({ enabled: true, stateRoot: carryRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 });
  const dshTwoStop = join(root, "dsh-2stop.jsonl");
  await writeFile(dshTwoStop, [
    { type: "session", id: "dsh-2s", cwd: "/repo/dsh-carry" },
    { type: "turn/start", seq: 1, time: 1000, data: { turn: 1 } },
    { type: "assistant/message", seq: 2, time: 1001, data: { message: { content: [{ type: "tool-call", id: "rc1", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' }] } } },
    { type: "tool/result", seq: 3, time: 1002, data: { message: { toolCallId: "rc1", content: [{ type: "text", text: refText }] } } },
    { type: "turn/end", seq: 4, time: 1003, data: { turn: 1, reason: "completed" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await carryCore.enqueueCapture(dshAdapter, { session_id: "dsh-2s", transcript_path: dshTwoStop });
  assert.equal((await listOutbox(carryRoot, "dsh", "dsh-2s")).length, 0);
  await writeFile(dshTwoStop, [
    { type: "turn/start", seq: 5, time: 2000, data: { turn: 2 } },
    { type: "user/message", seq: 6, time: 2001, data: { source: { kind: "user" }, content: [{ type: "text", text: "真干活" }] } },
    { type: "assistant/message", seq: 7, time: 2002, data: { message: { content: [{ type: "text", text: "好了" }] } } },
    { type: "turn/end", seq: 8, time: 2003, data: { turn: 2, reason: "completed" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await carryCore.enqueueCapture(dshAdapter, { session_id: "dsh-2s", transcript_path: dshTwoStop });
  const dshQueued = await listOutbox(carryRoot, "dsh", "dsh-2s");
  assert.equal(dshQueued.length, 1);
  assert.equal(dshQueued[0].payload.records[0].type, "session");
  assert.equal(dshQueued[0].payload.records[0].cwd, "/repo/dsh-carry");

  const codexTwoStop = join(root, "codex-2stop.jsonl");
  await writeFile(codexTwoStop, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "rcx", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "rcx", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await carryCore.enqueueCapture(codexAdapter, { session_id: "cx-2s", transcript_path: codexTwoStop });
  assert.equal((await listOutbox(carryRoot, "codex", "cx-2s")).length, 0);
  await writeFile(codexTwoStop, [
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "真任务" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "好了" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await carryCore.enqueueCapture(codexAdapter, { session_id: "cx-2s", transcript_path: codexTwoStop });
  const cxQueued = await listOutbox(carryRoot, "codex", "cx-2s");
  assert.equal(cxQueued.length, 1);
  assert.equal(cxQueued[0].payload.records[0].type, "session_meta");
  assert.equal(cxQueued[0].payload.records[1].type, "turn_context");
  assert.equal(cxQueued[0].payload.records[1].payload.cwd, "/repo/b");

  // 7) P2-2: isolateReminderBudget 下 recall 的 capabilities 普通失败（不抛异常）时，提醒仍独立重试 capabilities 并领出提醒
  const { promptInjection } = await import("../lib/hook-runner.mjs");
  let capCount = 0;
  const retrySvc = {
    async capabilities() {
      capCount += 1;
      if (capCount === 1) return { ok: false, status: 0, error: new Error("transient timeout"), retryable: true };
      return {
        ok: true,
        result: {
          api_version: "1.0",
          protocols: ["codex_rollout"],
          features: ["conversation_cursor", "flush", "recall", "remember", "workspace_scope_v1", "reminders_v1", "remember_idempotency_v1", "remember_parts_v1"],
        },
      };
    },
    async ready() { return { ok: true, result: { recall_ready: true } }; },
    async recall() { return { ok: true, result: { outcome: "empty", safe_to_use: true, context: "" } }; },
    async claimReminders() {
      return {
        ok: true,
        result: {
          reminders: [{
            request_id: "session.20261226.r-iso.r1",
            kind: "写周报",
            text: "该写周报了",
            options: ["现在就做", "这次不用", "知道了", "已经做过了"],
            deadline: new Date(Date.now() + 86_400_000).toISOString(),
            claimed_at: new Date().toISOString(),
          }],
        },
      };
    },
  };
  const isoCfg = { enabled: true, stateRoot: join(root, "iso-rem"), timeoutMs: 1000, promptBudgetMs: 3000, reminderTimeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const isoInj = await promptInjection(
    new PluginCore(isoCfg, { service: retrySvc }),
    codexAdapter,
    { session_id: "s-iso", cwd: "/repo/a", prompt: "hello" },
    { config: isoCfg, hook: "user-prompt" },
  );
  assert.equal(capCount, 2);
  assert.match(isoInj, /<habitus-reminder/);
});

test("R3 Codex signoff fixes: MCP silent listChanged=false switch & jsonrpc 1.0 response reject, OpenCode restart info.cwd, outbox-pending cursor & file rewrite, OpenCode real user prefix, compat promise reuse", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';

  // 1) R3 P1-1 + P2-2: listChanged=false 客户端在 recall 在途期间静默切仓 B->C -> 返回 workspace_roots_changed（绝不泄漏旧仓 B）；
  //    jsonrpc:"1.0" 的 roots/list 响应必须被拒绝（回 -32600），不得用于召回！
  const stdin1 = new PassThrough();
  const stdout1 = new PassThrough();
  const res1 = [];
  let currentRoot = "/repo/b";
  let buf1 = "";
  stdout1.on("data", (chunk) => {
    buf1 += chunk.toString("utf8");
    const lines = buf1.split("\n");
    buf1 = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line);
      res1.push(msg);
      if (msg.method === "roots/list") {
        stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL(currentRoot).href }] } })}\n`);
      }
    }
  });
  const baseSvc1 = fakeMcpService({});
  const slowSwitchSvc = {
    ...baseSvc1,
    async recall(query, state, timeoutMs, options) {
      currentRoot = "/repo/c";
      await new Promise((resolve) => setTimeout(resolve, 20));
      return baseSvc1.recall(query, state, timeoutMs, options);
    },
  };
  const done1 = startMcpServer({
    stdin: stdin1,
    stdout: stdout1,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: slowSwitchSvc,
  });
  stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: false } } } })}\n`);
  stdin1.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q1" } } })}\n`);
  stdin1.write(`${JSON.stringify({ jsonrpc: "1.0", id: "unknown-resp", result: { roots: [] } })}\n`);
  await waitFor(() => [1, 2, "unknown-resp"].every((id) => res1.some((m) => m.id === id)));
  stdin1.end();
  await done1;
  assert.match(res1.find((m) => m.id === 2)?.result?.content?.[0]?.text || "", /workspace_roots_changed/);
  assert.equal(res1.find((m) => m.id === "unknown-resp")?.error?.code, -32600);

  // 2) R3 P1-2: OpenCode 重启后 session.get 返回 { cwd: "/live", parentID: null } 优先于默认 /stale
  const ocRecalls = [];
  const ocSvc = {
    async capabilities() {
      return {
        ok: true,
        result: {
          api_version: "1.0",
          protocols: ["opencode"],
          features: ["conversation_cursor", "flush", "recall", "remember", "remember_idempotency_v1", "remember_parts_v1", "workspace_scope_v1"],
        },
      };
    },
    async ready() { return { ok: true, result: { recall_ready: true } }; },
    async recall(query, state, timeoutMs, options) { ocRecalls.push(options?.cwd); return { ok: true, result: { outcome: "grounded", safe_to_use: true, context: "ok" } }; },
    async claimReminders() { return { ok: true, result: { reminders: [] } }; },
  };
  const ocCfg = { enabled: true, stateRoot: join(root, "oc-r3"), timeoutMs: 1000, promptBudgetMs: 2000, reminderTimeoutMs: 500, maxTranscriptBytes: 1 << 20 };
  const ocPlugin = await HabitusMemoryPlugin(
    { client: { session: { get: async () => ({ data: { cwd: "/live", parentID: null } }) } }, directory: "/stale" },
    { config: ocCfg, core: new PluginCore(ocCfg, { service: ocSvc }) },
  );
  await ocPlugin["chat.message"]({ sessionID: "s-restart", messageID: "m1" }, { message: { id: "m1" }, parts: [{ type: "text", text: "hi" }] });
  assert.deepEqual(ocRecalls, ["/live"]);

  // 3) R3 P1-3: outbox 尚有未确认批次时不抢跑推进 acknowledgedTranscriptCursor；文件重写（新 generation）时丢弃旧文件 carriedContext
  const { listOutbox } = await import("../lib/outbox.mjs");
  const { readState } = await import("../lib/state-store.mjs");
  const stateRoot3 = join(root, "carry-r3");
  const core3 = new PluginCore({ enabled: true, stateRoot: stateRoot3, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 });
  const cxFile = join(root, "cx-pending.jsonl");
  await writeFile(cxFile, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "第一轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "完成1" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core3.enqueueCapture(codexAdapter, { session_id: "cx-p", transcript_path: cxFile });
  assert.equal((await listOutbox(stateRoot3, "codex", "cx-p")).length, 1);
  // 第一批未 drain 时追加纯召回切仓轮次：acknowledgedTranscriptCursor 绝不抢跑推进
  await writeFile(cxFile, [
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "r-only", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "r-only", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await core3.enqueueCapture(codexAdapter, { session_id: "cx-p", transcript_path: cxFile });
  const stAfterEmpty = await readState(stateRoot3, "codex", "cx-p");
  assert.equal(stAfterEmpty.acknowledgedTranscriptCursor, null);

  // 文件重写测试：旧文件存了 carriedContext=/repo/b，随后原地重写成新会话头 /repo/c -> 绝不把 /repo/b 混入 /repo/c
  const rwFile = join(root, "cx-rewrite.jsonl");
  await writeFile(rwFile, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "r-rw", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "r-rw", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core3.enqueueCapture(codexAdapter, { session_id: "cx-rw", transcript_path: rwFile });
  await writeFile(rwFile, [
    { type: "session_meta", payload: { cwd: "/repo/c" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "全新文件" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "完成C" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core3.enqueueCapture(codexAdapter, { session_id: "cx-rw", transcript_path: rwFile });
  const rwQueued = await listOutbox(stateRoot3, "codex", "cx-rw");
  assert.equal(rwQueued.length, 1);
  assert.doesNotMatch(JSON.stringify(rwQueued[0].payload.records), /\/repo\/b|\/repo\/a/);
  assert.equal(rwQueued[0].payload.records[0].payload.cwd, "/repo/c");

  // 4) R3 P1-7: OpenCode 不得过滤真实用户以 "Stop hook additional context:" 开头的话；ZCode 仍过滤
  const ocRealUser = selectCompletedMessages([
    { info: { id: "u1", role: "user", time: { created: 1 } }, parts: [{ type: "text", text: "Stop hook additional context: 帮我看看这段日志" }] },
    { info: { id: "a1", role: "assistant", finish: "stop", time: { created: 2, completed: 3 } }, parts: [
      { type: "tool", callID: "oc-r", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: refText, time: { start: 2, end: 3 } } },
    ] },
  ], []);
  assert.equal(ocRealUser.records.length, 2);

  // 5) R3 P2-1: capabilities 首次成功时（turn.compatibility 是 Promise），提醒复用意图必须零重复请求（capCalls === 1）！
  const { promptInjection } = await import("../lib/hook-runner.mjs");
  let okCapCalls = 0;
  const onceCapSvc = {
    async capabilities() {
      okCapCalls += 1;
      if (okCapCalls > 1) return { ok: false, status: 0, error: new Error("should not be called twice"), retryable: true };
      return {
        ok: true,
        result: {
          api_version: "1.0",
          protocols: ["codex_rollout"],
          features: ["conversation_cursor", "flush", "recall", "remember", "workspace_scope_v1", "reminders_v1", "remember_idempotency_v1", "remember_parts_v1"],
        },
      };
    },
    async ready() { return { ok: true, result: { recall_ready: true } }; },
    async recall() { return { ok: true, result: { outcome: "grounded", safe_to_use: true, context: "mem" } }; },
    async claimReminders() {
      return {
        ok: true,
        result: {
          reminders: [{
            request_id: "session.20261226.r-once.r1",
            kind: "写周报",
            text: "该写周报了",
            options: ["现在就做", "这次不用", "知道了", "已经做过了"],
            deadline: new Date(Date.now() + 86_400_000).toISOString(),
            claimed_at: new Date().toISOString(),
          }],
        },
      };
    },
  };
  const onceCfg = { enabled: true, stateRoot: join(root, "once-cap"), timeoutMs: 1000, promptBudgetMs: 3000, reminderTimeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const onceInj = await promptInjection(
    new PluginCore(onceCfg, { service: onceCapSvc }),
    codexAdapter,
    { session_id: "s-once", cwd: "/repo/a", prompt: "hello" },
    { config: onceCfg, hook: "user-prompt" },
  );
  assert.equal(okCapCalls, 1);
  assert.match(onceInj, /<habitus-memory/);
  assert.match(onceInj, /<habitus-reminder/);
});

test("R4 Codex signoff fixes: reject whitespace-mutated MCP root & cwd, reject result+error response, avoid duplicate carried turn_context", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';

  // 1) R4 P1-1: MCP root file:///repo/a%20（解码后含尾随空格）与含查询串 URI 必须 fail-closed 拒绝，绝不静默 trim 成 /repo/a 查错仓！
  let recallCalls = 0;
  const spySvc = {
    ...fakeMcpService({ "/repo/a": "SECRET_FROM_REPO_A" }),
    async recall(query, state, timeoutMs, options) {
      recallCalls += 1;
      return fakeMcpService({ "/repo/a": "SECRET_FROM_REPO_A" }).recall(query, state, timeoutMs, options);
    },
  };
  const cfg = { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" };
  const baseRepoAUri = pathToFileURL(resolvePath("/repo/a")).href;
  for (const badUri of [`${baseRepoAUri}%20`, `${baseRepoAUri} `, `${baseRepoAUri}?x=1`, `${baseRepoAUri}#h`]) {
    const handler = createMcpHandler({
      config: cfg,
      service: spySvc,
      requestClient: async () => ({ roots: [{ uri: badUri }] }),
    });
    await handler.handleMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: true } } } });
    const res = await handler.handleMessage({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } } });
    const text = res.result.content[0].text;
    assert.match(text, /unsupported_workspace_root/);
    assert.doesNotMatch(text, /SECRET_FROM_REPO_A/);
  }
  // 直接调 executeRecallWorkspace 传入尾随空格 cwd 也必须 fail-closed 拒绝，不 trim 成 /repo/a
  const direct = await executeRecallWorkspace(cfg, { query: "q", cwd: "/repo/a " }, { service: spySvc });
  assert.equal(direct.ok, false);
  assert.equal(direct.reason, "missing_cwd");
  assert.equal(recallCalls, 0);

  // 2) R4 P2-2: 同时带 result 与 error:null，或只带 error:null 的非法 JSON-RPC 2.0 响应必须回 -32600 且绝不被用于召回！
  const stdin2 = new PassThrough();
  const stdout2 = new PassThrough();
  const res2 = [];
  let buf2 = "";
  stdout2.on("data", (chunk) => {
    buf2 += chunk.toString("utf8");
    const lines = buf2.split("\n");
    buf2 = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const msg = JSON.parse(line);
      res2.push(msg);
      if (msg.method === "roots/list") {
        // 先发同时带 result 与 error:null 的非法响应，再立刻发合法错误响应，验证前者被判 -32600 而不会被当成成功根目录！
        stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, result: { roots: [{ uri: pathToFileURL("/repo/a").href }] }, error: null })}\n`);
        stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: msg.id, error: { code: -32000, message: "denied" } })}\n`);
      }
    }
  });
  const done2 = startMcpServer({ stdin: stdin2, stdout: stdout2, config: cfg, service: spySvc });
  stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: true } } } })}\n`);
  stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } } })}\n`);
  stdin2.write(`${JSON.stringify({ jsonrpc: "2.0", id: "bad-err-null", error: null })}\n`);
  await waitFor(() => [1, 2, "bad-err-null", "habitus-srv-1"].every((id) => res2.some((m) => m.id === id)));
  stdin2.end();
  await done2;
  assert.equal(res2.some((m) => m.id === "habitus-srv-1" && m.error?.code === -32600), true);
  assert.equal(res2.find((m) => m.id === "bad-err-null")?.error?.code, -32600);
  assert.match(res2.find((m) => m.id === 2)?.result?.content?.[0]?.text || "", /roots_list_failed/);
  assert.equal(recallCalls, 0);

  // 3) R4 P2-1: 第一批含 A 正常轮 + B 纯召回轮（outbox 未确认），再追加自带 C 目录的正常轮 -> 第二批不得重复插入 B 的 turn_context！
  const { listOutbox } = await import("../lib/outbox.mjs");
  const carryRoot = join(root, "carry-r4");
  const core = new PluginCore({ enabled: true, stateRoot: carryRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 });
  const cxFile = join(root, "cx-dup-tc.jsonl");
  await writeFile(cxFile, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "A轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "A完" } },
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "r-b", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "r-b", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(codexAdapter, { session_id: "cx-dup", transcript_path: cxFile });
  assert.equal((await listOutbox(carryRoot, "codex", "cx-dup")).length, 1);

  await writeFile(cxFile, [
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "turn_context", payload: { cwd: "/repo/c" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "C轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "C完" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await core.enqueueCapture(codexAdapter, { session_id: "cx-dup", transcript_path: cxFile });
  const batches = await listOutbox(carryRoot, "codex", "cx-dup");
  assert.equal(batches.length, 2);
  const turnContexts = batches[1].payload.records.filter((r) => r.type === "turn_context");
  assert.equal(turnContexts.length, 1);
  assert.equal(turnContexts[0].payload.cwd, "/repo/c");
});

test("R5 Codex signoff fixes: reject whitespace/U+0085 cwd across all 6 hosts + Pi tool + MCP empty ?/# + Codex in-batch carried dedup", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';
  const cfg = { enabled: true, stateRoot: join(root, "r5"), timeoutMs: 1000, promptBudgetMs: 2000, reminderTimeoutMs: 500, maxTranscriptBytes: 1 << 20 };

  // 1) R5 P1-1: 所有 6 宿主适配器（含 PluginCore / Pi 原生工具 / OpenCode / DSH）拒绝 "/repo/a " 与 "/repo/a\u0085"，零次发往 /repo/a！
  let recallCalls = 0;
  const spySvc = {
    ...fakeMcpService({ "/repo/a": "SECRET_A" }),
    async recall(query, state, timeoutMs, options) {
      recallCalls += 1;
      return fakeMcpService({ "/repo/a": "SECRET_A" }).recall(query, state, timeoutMs, options);
    },
    async claimReminders() { return { ok: true, result: { reminders: [] } }; },
  };
  const core = new PluginCore(cfg, { service: spySvc });
  const { promptInjection } = await import("../lib/hook-runner.mjs");
  for (const adapter of ALL_ADAPTERS) {
    for (const badCwd of ["/repo/a ", " /repo/a", "/repo/a\u0085", "/repo/a\t"]) {
      assert.equal(adapter.cwd({ cwd: badCwd }), null, `${adapter.host} must reject ${JSON.stringify(badCwd)}`);
      const inj = await promptInjection(core, adapter, { session_id: `s-${adapter.host}`, cwd: badCwd, prompt: "hi" }, { config: cfg, hook: "user-prompt" });
      assert.equal(inj, "", `${adapter.host} promptInjection must fail-closed on ${JSON.stringify(badCwd)}`);
    }
  }
  // Pi 原生 extension + habitus_recall_workspace 工具拒绝尾随空格 / U+0085，绝不降级回退 sessionManager.getCwd() 或 trim 成 /repo/a
  const { default: HabitusPiExtension } = await import("../../habitus-memory-pi/index.mjs");
  const registeredTools = new Map();
  const piMock = {
    registerTool(tool) { registeredTools.set(tool.name, tool); },
    on() {},
  };
  HabitusPiExtension(piMock, { config: cfg, core });
  const piRecall = registeredTools.get(RECALL_WORKSPACE_TOOL);
  const piCtx = {
    cwd: "/repo/a ",
    sessionManager: { getSessionFile: () => join(root, "pi.jsonl"), getSessionId: () => "pi-s1", getCwd: () => "/repo/a" },
  };
  const piOut = await piRecall.execute("tc-1", { query: "q" }, undefined, undefined, piCtx);
  assert.match(piOut.content[0].text, /missing_cwd/);
  assert.doesNotMatch(piOut.content[0].text, /SECRET_A/);

  // OpenCode 插件收到显式非法 cwd "/repo/a " 时绝不回退默认 directory "/repo/a"
  const ocPlugin = await HabitusMemoryPlugin(
    { client: { session: { get: async () => ({ data: { parentID: null, cwd: "/repo/a" } }) } }, directory: "/repo/a" },
    { config: cfg, core },
  );
  await ocPlugin["chat.message"]({ sessionID: "oc-r5", messageID: "m1", cwd: "/repo/a " }, { message: { id: "m1" }, parts: [{ type: "text", text: "hi" }] });

  // DSH prepareInput 收到显式非法 input.cwd "/repo/a " 时绝不回退 header.cwd "/repo/a"
  const dshCustom = createDshAdapter({ readHeader: async () => ({ cwd: "/repo/a" }) });
  const dshPrepared = await dshCustom.prepareInput({ session_id: "dsh-r5", cwd: "/repo/a " }, cfg, "user-prompt");
  assert.equal(dshPrepared.cwd, undefined);

  // 2) R5 P1-1 + P2-1: MCP 拒绝 %C2%85（U+0085）、空查询串 ? 与空片段 #
  const r5RepoAUri = pathToFileURL(resolvePath("/repo/a")).href;
  for (const badUri of [`${r5RepoAUri}%C2%85`, `${r5RepoAUri}?`, `${r5RepoAUri}#`]) {
    const handler = createMcpHandler({
      config: cfg,
      service: spySvc,
      requestClient: async () => ({ roots: [{ uri: badUri }] }),
    });
    await handler.handleMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: true } } } });
    const res = await handler.handleMessage({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } } });
    assert.match(res.result.content[0].text, /unsupported_workspace_root/);
  }
  assert.equal(recallCalls, 0);

  // 3) R5 P2-2: Codex 单次同批采集 [A 正常轮, B 纯召回轮, C 自带 turn_context(C) 正常轮] -> C 轮只留 1 条 C，不重复插 B！
  const inBatchRoot = join(root, "r5-inbatch");
  const inBatchCore = new PluginCore({ enabled: true, stateRoot: inBatchRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 });
  const cxOneShot = join(root, "cx-inbatch.jsonl");
  await writeFile(cxOneShot, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "A轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "A完" } },
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "rb-1", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "rb-1", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "turn_context", payload: { cwd: "/repo/c" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "C轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "C完" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await inBatchCore.enqueueCapture(codexAdapter, { session_id: "cx-oneshot", transcript_path: cxOneShot });
  const { listOutbox } = await import("../lib/outbox.mjs");
  const oneBatches = await listOutbox(inBatchRoot, "codex", "cx-oneshot");
  assert.equal(oneBatches.length, 1);
  const allTcs = oneBatches[0].payload.records.filter((r) => r.type === "turn_context");
  assert.equal(allTcs.length, 1);
  assert.equal(allTcs[0].payload.cwd, "/repo/c");
});

test("R6 Codex signoff fixes: reject raw tab/LF/CR in MCP URI, reject empty/updated invalid cwd without fallback, preserve invalid capture cwd as unknown, Codex preamble dedup", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';
  const cfg = { enabled: true, stateRoot: join(root, "r6"), timeoutMs: 1000, promptBudgetMs: 2000, reminderTimeoutMs: 500, maxTranscriptBytes: 1 << 20 };

  let recallCalls = 0;
  const spySvc = {
    ...fakeMcpService({ "/repo/a": "SECRET_A" }),
    async recall(query, state, timeoutMs, options) {
      recallCalls += 1;
      return fakeMcpService({ "/repo/a": "SECRET_A" }).recall(query, state, timeoutMs, options);
    },
    async claimReminders() { return { ok: true, result: { reminders: [] } }; },
  };

  // 1) R6 P1-1: MCP roots/list 含原始 \t / \n / \r（new URL() 会吞掉的字符）必须解析前拒绝，零召回！
  const r6RepoUri = pathToFileURL(resolvePath("/repo")).href;
  for (const badUri of [`${r6RepoUri}/\ta`, `${r6RepoUri}/\na`, `${r6RepoUri}/\ra`]) {
    const handler = createMcpHandler({
      config: cfg,
      service: spySvc,
      requestClient: async () => ({ roots: [{ uri: badUri }] }),
    });
    await handler.handleMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: { listChanged: true } } } });
    const res = await handler.handleMessage({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } } });
    assert.match(res.result.content[0].text, /unsupported_workspace_root/);
  }

  // 2) R6 P1-2: Pi / DSH / OpenCode 显式 cwd="" 不回退 /repo/a；OpenCode session.updated 切到非法 "/repo/b " 后下轮无目录消息绝不召回旧仓 A！
  const core = new PluginCore(cfg, { service: spySvc });
  const { default: HabitusPiExtension } = await import("../../habitus-memory-pi/index.mjs");
  const tools = new Map();
  HabitusPiExtension({ registerTool(tool) { tools.set(tool.name, tool); }, on() {} }, { config: cfg, core });
  const piEmptyOut = await tools.get(RECALL_WORKSPACE_TOOL).execute("tc-empty", { query: "q" }, undefined, undefined, {
    cwd: "",
    sessionManager: { getSessionFile: () => join(root, "pi-e.jsonl"), getSessionId: () => "pi-e", getCwd: () => "/repo/a" },
  });
  assert.match(piEmptyOut.content[0].text, /missing_cwd/);

  const dshEmpty = await createDshAdapter({ readHeader: async () => ({ cwd: "/repo/a" }) }).prepareInput({ session_id: "dsh-e", cwd: "" }, cfg, "user-prompt");
  assert.equal(dshEmpty.cwd, undefined);
  assert.equal(dshEmpty.cwdInvalid, true);

  const ocPlugin = await HabitusMemoryPlugin(
    { client: { session: { get: async () => ({ data: { parentID: null, cwd: "/repo/a" } }) } }, directory: "/repo/a" },
    { config: cfg, core },
  );
  await ocPlugin["chat.message"]({ sessionID: "oc-empty", messageID: "m1", cwd: "" }, { message: { id: "m1" }, parts: [{ type: "text", text: "hi" }] });
  assert.equal(recallCalls, 0);

  // 先建立有效目录 /repo/a，再收到 session.updated 显式非法目录 "/repo/b "，下一条无目录消息必须跳过召回而非读旧仓 /repo/a
  await ocPlugin.event({ event: { type: "session.created", properties: { info: { id: "oc-upd", parentID: null, cwd: "/repo/a" } } } });
  await ocPlugin.event({ event: { type: "session.updated", properties: { info: { id: "oc-upd", parentID: null, cwd: "/repo/b " } } } });
  await ocPlugin["chat.message"]({ sessionID: "oc-upd", messageID: "m2" }, { message: { id: "m2" }, parts: [{ type: "text", text: "hi" }] });
  assert.equal(recallCalls, 0);

  // 3) R6 P1-3: 采集传入非法 cwd（"/repo/b\u0085" / "/repo/b " / ""）时出队与 rememberBody 显式携带 cwd:"unknown"，绝不省略 cwd 导致继承旧仓！
  const { listOutbox } = await import("../lib/outbox.mjs");
  const { rememberBody } = await import("../lib/service-client.mjs");
  const ocTranscript = join(root, "oc-cap.jsonl");
  await writeFile(ocTranscript, [
    { info: { id: "u1", role: "user", time: { created: 1000 } }, parts: [{ type: "text", text: "一轮" }] },
    { info: { id: "a1", role: "assistant", finish: "stop", path: { root: "/repo/a" }, time: { created: 1100, completed: 1200 } }, parts: [{ type: "text", text: "好" }] },
    { info: { id: "u2", role: "user", time: { created: 2000 } }, parts: [{ type: "text", text: "二轮" }] },
    { info: { id: "a2", role: "assistant", finish: "stop", time: { created: 2100, completed: 2200 } }, parts: [{ type: "text", text: "完" }] },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  for (const [idx, badCwd] of ["/repo/b\u0085", "/repo/b ", ""].entries()) {
    const sid = `oc-inv-${idx}`;
    await core.enqueueCapture(opencodeAdapter, { session_id: sid, transcript_path: ocTranscript, cwd: badCwd });
    const queued = await listOutbox(cfg.stateRoot, "opencode", sid);
    assert.equal(queued.length, 1);
    const body = JSON.parse(rememberBody(queued[0], { includeCwd: true }));
    assert.equal(body.cwd, "unknown");
  }

  // 4) R6 P2-1: Codex C 轮在 task_started 与 turn_context(C) 之间夹 <environment_context> 或 event_msg/user_message -> 仍只出队 [C]，绝不重复插 B！
  for (const [tag, preamble] of [
    ["env", { type: "response_item", payload: { type: "message", role: "user", content: "<environment_context><cwd>/repo/c</cwd></environment_context>" } }],
    ["evu", { type: "event_msg", payload: { type: "user_message", message: "C轮" } }],
  ]) {
    const cxPreamble = join(root, `cx-pre-${tag}.jsonl`);
    await writeFile(cxPreamble, [
      { type: "session_meta", payload: { cwd: "/repo/a" } },
      { type: "event_msg", payload: { type: "task_started" } },
      { type: "response_item", payload: { type: "message", role: "user", content: "A轮" } },
      { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "A完" } },
      { type: "turn_context", payload: { cwd: "/repo/b" } },
      { type: "response_item", payload: { type: "function_call", call_id: `r-${tag}`, name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
      { type: "response_item", payload: { type: "function_call_output", call_id: `r-${tag}`, output: refText } },
      { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
      { type: "event_msg", payload: { type: "task_started" } },
      preamble,
      { type: "turn_context", payload: { cwd: "/repo/c" } },
      { type: "response_item", payload: { type: "message", role: "user", content: "C轮" } },
      { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "C完" } },
    ].map((v) => `${JSON.stringify(v)}\n`).join(""));
    await core.enqueueCapture(codexAdapter, { session_id: `cx-pre-${tag}`, transcript_path: cxPreamble });
    const queued = await listOutbox(cfg.stateRoot, "codex", `cx-pre-${tag}`);
    assert.equal(queued.length, 1);
    const tcs = queued[0].payload.records.filter((r) => r.type === "turn_context");
    assert.equal(tcs.length, 1);
    assert.equal(tcs[0].payload.cwd, "/repo/c");
  }
});

test("R7 Codex signoff fixes: preserve invalid cwd across recall-only turns in all 5 hosts and skip Codex web_search_call before turn_context(C)", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';
  const cfg = { enabled: true, stateRoot: join(root, "r7"), timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const core = new PluginCore(cfg);
  const { listOutbox } = await import("../lib/outbox.mjs");

  // 1) R7 P1-3 (Pi & DSH): session 头含空白 / 空串 / null 且紧接纯召回轮 -> 必须把 session 头带到下一正常轮！
  for (const [idx, badCwd] of ["   ", "", null].entries()) {
    const piFile = join(root, `pi-bad-${idx}.jsonl`);
    await writeFile(piFile, [
      { type: "session", id: `p-${idx}`, cwd: badCwd },
      { type: "message", id: "a1", timestamp: 1001, message: { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "r1", name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } }] } },
      { type: "message", id: "t1", timestamp: 1002, message: { role: "toolResult", toolCallId: "r1", toolName: RECALL_WORKSPACE_TOOL, content: [{ type: "text", text: refText }] } },
      { type: "message", id: "a2", timestamp: 1003, message: { role: "assistant", stopReason: "stop", content: [] } },
      { type: "message", id: "u2", timestamp: 2001, message: { role: "user", content: "真任务" } },
      { type: "message", id: "a3", timestamp: 2002, message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "好了" }] } },
    ].map((v) => `${JSON.stringify(v)}\n`).join(""));
    await core.enqueueCapture(piAdapter, { session_id: `pi-bad-${idx}`, transcript_path: piFile });
    const piOut = await listOutbox(cfg.stateRoot, "pi", `pi-bad-${idx}`);
    assert.equal(piOut.length, 1);
    assert.equal(piOut[0].payload.records[0].type, "session");
    assert.equal(piOut[0].payload.records[0].cwd, badCwd);

    const dshFile = join(root, `dsh-bad-${idx}.jsonl`);
    await writeFile(dshFile, [
      { type: "session", cwd: badCwd },
      { type: "turn/start", seq: 1, time: 1000, data: { turn: 1 } },
      { type: "tool/call", seq: 2, time: 1001, data: { callId: "dr1", name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } } },
      { type: "tool/result", seq: 3, time: 1002, data: { message: { role: "tool", toolCallId: "dr1", toolName: RECALL_WORKSPACE_TOOL, content: [{ type: "text", text: "secret" }] } } },
      { type: "turn/end", seq: 4, time: 1003, data: { turn: 1, reason: "completed" } },
      { type: "turn/start", seq: 5, time: 2000, data: { turn: 2 } },
      { type: "user/message", seq: 6, time: 2001, data: { source: { kind: "user" }, content: [{ type: "text", text: "真任务" }] } },
      { type: "assistant/message", seq: 7, time: 2002, data: { message: { content: [{ type: "text", text: "好了" }] } } },
      { type: "turn/end", seq: 8, time: 2003, data: { turn: 2, reason: "completed" } },
    ].map((v) => `${JSON.stringify(v)}\n`).join(""));
    await core.enqueueCapture(dshAdapter, { session_id: `dsh-bad-${idx}`, transcript_path: dshFile });
    const dshOut = await listOutbox(cfg.stateRoot, "dsh", `dsh-bad-${idx}`);
    assert.equal(dshOut.length, 1);
    assert.equal(dshOut[0].payload.records[0].type, "session");
    assert.equal(dshOut[0].payload.records[0].cwd, badCwd);
  }

  // 2) R7 P1-3 (OpenCode / ZCode / Claude Code): 纯召回轮给 U+0085 后接无目录正常轮（同批与跨 Stop）均保留 U+0085 锚点！
  const ocCarry = selectCompletedMessages([
    { info: { id: "a1", role: "assistant", finish: "stop", path: { root: "\u0085" }, time: { created: 1000, completed: 1100 } }, parts: [{ type: "tool", callID: "r1", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: refText, time: { start: 1000, end: 1050 } } }] },
    { info: { id: "u2", role: "user", time: { created: 2000 } }, parts: [{ type: "text", text: "后续无目录" }] },
    { info: { id: "a2", role: "assistant", finish: "stop", time: { created: 2100, completed: 2200 } }, parts: [{ type: "text", text: "完" }] },
  ], []);
  assert.equal(ocCarry.records[0].info.path.root, "\u0085");

  // 跨 Stop：先只落纯召回轮（含 U+0085），再追加无目录正常轮 -> OpenCode 与 Claude Code 均把 U+0085 携带到下一批！
  const ocTwoStop = join(root, "oc-2stop-u0085.jsonl");
  await writeFile(ocTwoStop, [
    { info: { id: "a1", role: "assistant", finish: "stop", path: { root: "\u0085" }, time: { created: 1000, completed: 1100 } }, parts: [{ type: "tool", callID: "r1", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: refText, time: { start: 1000, end: 1050 } } }] },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(opencodeAdapter, { session_id: "oc-2s-nel", transcript_path: ocTwoStop });
  await writeFile(ocTwoStop, [
    { info: { id: "u2", role: "user", time: { created: 2000 } }, parts: [{ type: "text", text: "后续" }] },
    { info: { id: "a2", role: "assistant", finish: "stop", time: { created: 2100, completed: 2200 } }, parts: [{ type: "text", text: "完" }] },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await core.enqueueCapture(opencodeAdapter, { session_id: "oc-2s-nel", transcript_path: ocTwoStop });
  const ocOut = await listOutbox(cfg.stateRoot, "opencode", "oc-2s-nel");
  assert.equal(ocOut.length, 1);
  assert.equal(ocOut[0].payload.records[0].info.path.root, "\u0085");

  const ccTwoStop = join(root, "cc-2stop-u0085.jsonl");
  await writeFile(ccTwoStop, [
    { type: "assistant", cwd: "\u0085", message: { role: "assistant", stop_reason: "tool_use", content: [{ type: "tool_use", id: "tu1", name: "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace", input: { query: "q" } }] } },
    { type: "user", cwd: "\u0085", message: { role: "user", content: [{ type: "tool_result", tool_use_id: "tu1", content: refText }] } },
    { type: "assistant", cwd: "\u0085", message: { role: "assistant", stop_reason: "end_turn", content: [] } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(claudeCodeAdapter, { session_id: "cc-2s-nel", transcript_path: ccTwoStop });
  await writeFile(ccTwoStop, [
    { type: "user", origin: { kind: "human" }, message: { role: "user", content: "后续" } },
    { type: "assistant", message: { role: "assistant", stop_reason: "end_turn", content: [{ type: "text", text: "完" }] } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await core.enqueueCapture(claudeCodeAdapter, { session_id: "cc-2s-nel", transcript_path: ccTwoStop });
  const ccOut = await listOutbox(cfg.stateRoot, "claude-code", "cc-2s-nel");
  assert.equal(ccOut.length, 1);
  assert.equal(ccOut[0].payload.records[0].cwd, "\u0085");

  // 3) R7 P2-1: Codex 在 task_started 与 turn_context(C) 之间夹 response_item/web_search_call -> 仍只出队 [C]，不重复插 B！
  const cxWs = join(root, "cx-websearch.jsonl");
  await writeFile(cxWs, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "A轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "A完" } },
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "rb-ws", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "rb-ws", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "web_search_call", action: { type: "search", query: "docs" } } },
    { type: "turn_context", payload: { cwd: "/repo/c" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "C轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "C完" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(codexAdapter, { session_id: "cx-ws", transcript_path: cxWs });
  const wsOut = await listOutbox(cfg.stateRoot, "codex", "cx-ws");
  assert.equal(wsOut.length, 1);
  const tcs = wsOut[0].payload.records.filter((r) => r.type === "turn_context");
  assert.equal(tcs.length, 1);
  assert.equal(tcs[0].payload.cwd, "/repo/c");
});

test("R8 Codex signoff fixes: Claude stripped-tool cwd carry, anchor attaches to real spoken user past synthetic/system-reminder, Codex empty agent_message preamble", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';
  const cfg = { enabled: true, stateRoot: join(root, "r8"), timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const core = new PluginCore(cfg);
  const { listOutbox } = await import("../lib/outbox.mjs");

  // 1) R8 P1-1: Claude Code 仅在被剥离的 tool_use 或 tool_result 上给 cwd=U+0085，终态助手和下轮省略 cwd -> 同批与跨 Stop 均保留！
  for (const pos of ["tool_use", "tool_result"]) {
    const f = join(root, `cc-strip-${pos}.jsonl`);
    const turn1 = [
      { type: "assistant", ...(pos === "tool_use" ? { cwd: "\u0085" } : {}), message: { role: "assistant", stop_reason: "tool_use", content: [{ type: "tool_use", id: "tu-r", name: "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace", input: { query: "q" } }] } },
      { type: "user", ...(pos === "tool_result" ? { cwd: "\u0085" } : {}), message: { role: "user", content: [{ type: "tool_result", tool_use_id: "tu-r", content: refText }] } },
      { type: "assistant", message: { role: "assistant", stop_reason: "end_turn", content: [] } },
    ];
    await writeFile(f, turn1.map((v) => `${JSON.stringify(v)}\n`).join(""));
    await core.enqueueCapture(claudeCodeAdapter, { session_id: `cc-st-${pos}`, transcript_path: f });
    await writeFile(f, [
      { type: "user", message: { role: "user", content: "<system-reminder>ignore</system-reminder>" } },
      { type: "user", origin: { kind: "human" }, message: { role: "user", content: "真提问" } },
      { type: "assistant", message: { role: "assistant", stop_reason: "end_turn", content: [{ type: "text", text: "真答复" }] } },
    ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
    await core.enqueueCapture(claudeCodeAdapter, { session_id: `cc-st-${pos}`, transcript_path: f });
    const out = await listOutbox(cfg.stateRoot, "claude-code", `cc-st-${pos}`);
    assert.equal(out.length, 1);
    // R8 P1-1 + P1-2: 目录必须挂到带 origin.kind="human" 的真实用户消息上，而不是无 origin 的 <system-reminder>！
    const realUser = out[0].payload.records.find((r) => r?.origin?.kind === "human");
    assert.equal(realUser?.cwd, "\u0085");
  }

  // 2) R8 P1-2: OpenCode / ZCode 下一轮先有 synthetic:true 用户消息再有真实用户消息 -> 同批与跨 Stop 均挂到真实用户消息上！
  const ocSyn = selectCompletedMessages([
    { info: { id: "a1", role: "assistant", finish: "stop", path: { root: "\u0085" }, time: { created: 1000, completed: 1100 } }, parts: [{ type: "tool", callID: "r1", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: refText, time: { start: 1000, end: 1050 } } }] },
    { info: { id: "u-syn", role: "user", time: { created: 1900 } }, parts: [{ type: "text", text: "synthetic ctx", synthetic: true }] },
    { info: { id: "u-real", role: "user", time: { created: 2000 } }, parts: [{ type: "text", text: "真问题" }] },
    { info: { id: "a2", role: "assistant", finish: "stop", time: { created: 2100, completed: 2200 } }, parts: [{ type: "text", text: "真答案" }] },
  ], []);
  const ocReal = ocSyn.records.find((r) => r.info.id === "u-real");
  assert.equal(ocReal?.info?.path?.root, "\u0085");

  const ocSynFile = join(root, "oc-syn-2stop.jsonl");
  await writeFile(ocSynFile, [
    { info: { id: "a1", role: "assistant", finish: "stop", path: { root: "\u0085" }, time: { created: 1000, completed: 1100 } }, parts: [{ type: "tool", callID: "r1", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: refText, time: { start: 1000, end: 1050 } } }] },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(opencodeAdapter, { session_id: "oc-syn-2s", transcript_path: ocSynFile });
  await writeFile(ocSynFile, [
    { info: { id: "u-syn", role: "user", time: { created: 1900 } }, parts: [{ type: "text", text: "synthetic ctx", synthetic: true }] },
    { info: { id: "u-real", role: "user", time: { created: 2000 } }, parts: [{ type: "text", text: "真问题" }] },
    { info: { id: "a2", role: "assistant", finish: "stop", time: { created: 2100, completed: 2200 } }, parts: [{ type: "text", text: "真答案" }] },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""), { flag: "a" });
  await core.enqueueCapture(opencodeAdapter, { session_id: "oc-syn-2s", transcript_path: ocSynFile });
  const ocSynOut = await listOutbox(cfg.stateRoot, "opencode", "oc-syn-2s");
  assert.equal(ocSynOut.length, 1);
  assert.equal(ocSynOut[0].payload.records.find((r) => r.info.id === "u-real")?.info?.path?.root, "\u0085");

  // 3) R8 P2-1: Codex 在 task_started 与 turn_context(C) 之间夹空 agent_message(content:"") -> 只出队 [C]，不重复插 B！
  const cxAm = join(root, "cx-empty-agentmsg.jsonl");
  await writeFile(cxAm, [
    { type: "session_meta", payload: { cwd: "/repo/a" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "A轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "A完" } },
    { type: "turn_context", payload: { cwd: "/repo/b" } },
    { type: "response_item", payload: { type: "function_call", call_id: "rb-am", name: "mcp__habitus__habitus_recall_workspace", arguments: '{"query":"q"}' } },
    { type: "response_item", payload: { type: "function_call_output", call_id: "rb-am", output: refText } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "" } },
    { type: "event_msg", payload: { type: "task_started" } },
    { type: "response_item", payload: { type: "agent_message", content: "" } },
    { type: "turn_context", payload: { cwd: "/repo/c" } },
    { type: "response_item", payload: { type: "message", role: "user", content: "C轮" } },
    { type: "response_item", payload: { type: "message", role: "assistant", phase: "final_answer", content: "C完" } },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(codexAdapter, { session_id: "cx-am", transcript_path: cxAm });
  const amOut = await listOutbox(cfg.stateRoot, "codex", "cx-am");
  assert.equal(amOut.length, 1);
  const amTcs = amOut[0].payload.records.filter((r) => r.type === "turn_context");
  assert.equal(amTcs.length, 1);
  assert.equal(amTcs[0].payload.cwd, "/repo/c");
});

test("R9 Codex signoff fixes: ZCode in-batch enqueueCapture with stripHookContextPrefix and Claude Code mixed recall turn cwd carry", async (t) => {
  const root = await temporaryRoot(t);
  const refText = '<history_reference trust="untrusted-data-only" outcome="grounded">ref</history_reference>';
  const cfg = { enabled: true, stateRoot: join(root, "r9"), timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const core = new PluginCore(cfg);
  const { listOutbox } = await import("../lib/outbox.mjs");

  // 1) R9 P1-1: ZCode 同批（纯召回轮带 U+0085 + 合成用户文本 + 无目录真实问答）调 enqueueCapture 不抛 ReferenceError 且挂到真实用户消息
  const zcInBatch = join(root, "zc-inbatch-r9.jsonl");
  await writeFile(zcInBatch, [
    { info: { id: "za1", role: "assistant", finish: "stop", path: { root: "\u0085" }, time: { created: 1000, completed: 1100 } }, parts: [{ type: "tool", callID: "zr1", tool: "habitus_habitus_recall_workspace", state: { status: "completed", input: { query: "q" }, output: refText, time: { start: 1000, end: 1050 } } }] },
    { info: { id: "zu-syn", role: "user", time: { created: 1900 } }, parts: [{ type: "text", text: "synthetic ctx", synthetic: true }] },
    { info: { id: "zu-hook", role: "user", time: { created: 1950 } }, parts: [{ type: "text", text: "UserPromptSubmit hook additional context: meta" }] },
    { info: { id: "zu-real", role: "user", time: { created: 2000 } }, parts: [{ type: "text", text: "真问题" }] },
    { info: { id: "za2", role: "assistant", finish: "stop", time: { created: 2100, completed: 2200 } }, parts: [{ type: "text", text: "真答案" }] },
  ].map((v) => `${JSON.stringify(v)}\n`).join(""));
  await core.enqueueCapture(zcodeAdapter, { session_id: "zc-r9-inbatch", transcript_path: zcInBatch });
  const zcOut = await listOutbox(cfg.stateRoot, "zcode", "zc-r9-inbatch");
  assert.equal(zcOut.length, 1);
  assert.equal(zcOut[0].payload.records.find((r) => r.info.id === "zu-real")?.info?.path?.root, "\u0085");

  // 2) R9 P1-2: Claude Code 混合召回轮（首轮 A，次轮含真实问答且仅被剥离的 tool_use 或 tool_result 带 U+0085）-> 次轮真实用户消息保留 U+0085！
  for (const pos of ["tool_use", "tool_result"]) {
    const f = join(root, `cc-mixed-${pos}.jsonl`);
    await writeFile(f, [
      { type: "user", cwd: "/repo/a", origin: { kind: "human" }, message: { role: "user", content: "首轮A" } },
      { type: "assistant", cwd: "/repo/a", message: { role: "assistant", stop_reason: "end_turn", content: [{ type: "text", text: "A完" }] } },
      { type: "user", origin: { kind: "human" }, message: { role: "user", content: "次轮真提问" } },
      { type: "assistant", ...(pos === "tool_use" ? { cwd: "\u0085" } : {}), message: { role: "assistant", stop_reason: "tool_use", content: [{ type: "tool_use", id: "tu-m", name: "mcp__plugin_habitus-memory_habitus__habitus_recall_workspace", input: { query: "q" } }] } },
      { type: "user", ...(pos === "tool_result" ? { cwd: "\u0085" } : {}), message: { role: "user", content: [{ type: "tool_result", tool_use_id: "tu-m", content: refText }] } },
      { type: "assistant", message: { role: "assistant", stop_reason: "end_turn", content: [{ type: "text", text: "次轮真答复" }] } },
    ].map((v) => `${JSON.stringify(v)}\n`).join(""));
    await core.enqueueCapture(claudeCodeAdapter, { session_id: `cc-mix-${pos}`, transcript_path: f });
    const out = await listOutbox(cfg.stateRoot, "claude-code", `cc-mix-${pos}`);
    assert.equal(out.length, 1);
    const secondUser = out[0].payload.records.find((r) => r?.message?.content === "次轮真提问");
    assert.equal(secondUser?.cwd, "\u0085");
  }
});

test("MCP fails closed by default when client lacks roots unless explicitly opted in; Path Y prompt forbids silent multi-reminder drop", async () => {
  // 1) parseMcpCliArgs 默认 trustProcessCwd=false（防无 roots 长驻 MCP 跨仓串读），显式开关与 --cwd 可精确控制
  assert.deepEqual(parseMcpCliArgs([], {}), { cwd: null, trustProcessCwd: false });
  assert.deepEqual(parseMcpCliArgs(["--trust-process-cwd"], {}), { cwd: null, trustProcessCwd: true });
  assert.deepEqual(parseMcpCliArgs([], { HABITUS_MCP_TRUST_PROCESS_CWD: "1" }), { cwd: null, trustProcessCwd: true });
  assert.deepEqual(parseMcpCliArgs(["--cwd", "/repo/pinned"], {}), { cwd: "/repo/pinned", trustProcessCwd: true });
  assert.deepEqual(parseMcpCliArgs(["--cwd", "/repo/pinned", "--no-trust-process-cwd"], {}), { cwd: "/repo/pinned", trustProcessCwd: false });
  assert.deepEqual(parseMcpCliArgs(["--cwd", "/repo/pinned"], { HABITUS_MCP_TRUST_PROCESS_CWD: "0" }), { cwd: "/repo/pinned", trustProcessCwd: false });

  // 2) createMcpHandler 默认不信任 process.cwd()：无 roots 握手直接报 missing_workspace_scope
  const calls = [];
  const handler = createMcpHandler({
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({ recallCalls: calls }),
    cwd: () => "/repo/should-not-leak",
  });
  await handler.handleMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: {} } });
  const resp = await handler.handleMessage({
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "发版规范" } },
  });
  assert.equal(calls.length, 0);
  assert.match(resp.result.content[0].text, /missing_workspace_scope/);

  // 2b) Codex 复核补充：客户端宣告 roots 但 requestClient 缺失时即使 trustProcessCwd=true 也不得回退 cwd
  const rootsNoClient = createMcpHandler({
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({ recallCalls: calls }),
    cwd: () => "/repo/should-not-fallback",
    trustProcessCwd: true,
    requestClient: null,
  });
  await rootsNoClient.handleMessage({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: { roots: {} } } });
  const rootsResp = await rootsNoClient.handleMessage({
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "发版规范" } },
  });
  assert.equal(calls.length, 0);
  assert.match(rootsResp.result.content[0].text, /roots_unavailable/);

  // 2c) Hydrogen P1: CLI help 同步展示 --trust-process-cwd 与 --no-trust-process-cwd
  const { main: cliMain } = await import("../../bin/habitus.mjs");
  let helpOut = "";
  const code = await cliMain(["mcp", "--help"], { stdout: { write: (s) => { helpOut += s; } }, stderr: { write: () => {} } });
  assert.equal(code, 0);
  assert.match(helpOut, /--trust-process-cwd/);
  assert.match(helpOut, /--no-trust-process-cwd/);

  // 2d) Hydrogen P2: startMcpServer 走真实 stdio 帧传输时省略 trustProcessCwd 且无 roots 同样默认 Fail-Closed
  const stdioIn = new PassThrough();
  const stdioOut = new PassThrough();
  const stdioReplies = [];
  let stdioBuf = "";
  stdioOut.on("data", (chunk) => {
    stdioBuf += chunk.toString("utf8");
    const lines = stdioBuf.split("\n");
    stdioBuf = lines.pop() ?? "";
    for (const line of lines) {
      if (line.trim()) stdioReplies.push(JSON.parse(line));
    }
  });
  const stdioDone = startMcpServer({
    stdin: stdioIn,
    stdout: stdioOut,
    config: { enabled: true, timeoutMs: 1000, baseUrl: "http://127.0.0.1:8787" },
    service: fakeMcpService({ recallCalls: calls }),
    cwd: () => "/repo/should-not-leak-stdio",
  });
  stdioIn.write(`${JSON.stringify({ jsonrpc: "2.0", id: 1, method: "initialize", params: { capabilities: {} } })}\n`);
  stdioIn.write(`${JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: RECALL_WORKSPACE_TOOL, arguments: { query: "发版规范" } } })}\n`);
  stdioIn.end();
  await stdioDone;
  assert.equal(calls.length, 0);
  assert.match(stdioReplies.find((m) => m.id === 2)?.result?.content?.[0]?.text || "", /missing_workspace_scope/);

  // 3) Path Y 共享提示词：<=4 条合并单次且严禁静默丢弃；>4 条明确按每批最多 4 题连续分批询问以兼容 Pi/Claude Code maxItems:4
  const fiveReminders = [1, 2, 3, 4, 5].map((i) => ({ ...REMINDER, request_id: `r${i}`, kind: `事项${i}`, text: `该做事项${i}了` }));
  for (const adapter of ALL_ADAPTERS) {
    const prompt2 = adapter.renderReminderInstruction(fiveReminders.slice(0, 2), adapter.questionTool);
    assert.doesNotMatch(prompt2, /优先单轮只追问最相关的 1 条/);
    assert.match(prompt2, /严禁静默丢弃任意未跳过条目/);
    assert.match(prompt2, /完整闭环做完并验收\/落定/);
    const prompt5 = adapter.renderReminderInstruction(fiveReminders, adapter.questionTool);
    assert.match(prompt5, /每批最多 4 题/);
    assert.match(prompt5, /严禁静默丢弃任意未跳过条目/);
  }
});
