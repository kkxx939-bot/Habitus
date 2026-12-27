import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";

import HabitusMemoryExtension from "../../habitus-memory-pi/index.mjs";
import { hostAdapter } from "../../habitus-memory-pi/scripts/host-adapter.mjs";
import { QUESTION_TOOL, questionTool } from "../../habitus-memory-pi/scripts/question-tool.mjs";
import { RECALL_WORKSPACE_TOOL } from "../../habitus-memory-pi/scripts/recall-tool.mjs";
import { HARNESS_REGISTRY } from "../../harnesses.mjs";
import { executePluginLifecycle } from "../../install-memory-plugin.mjs";
import { fileEntryPath } from "../../registrations.mjs";
import { createContextInjection } from "../lib/hook-runner.mjs";
import { requireHostAdapter } from "../lib/host-adapter.mjs";
import { PluginCore } from "../lib/plugin-core.mjs";

const FEATURES = ["conversation_cursor", "flush", "recall", "remember", "remember_idempotency_v1", "workspace_scope_v1"];

async function temporaryRoot(t) {
  const root = await mkdtemp(join(tmpdir(), "habitus-pi-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

function fakeService({
  reminders = [],
  context = "",
  remembered = [],
  recallCalls = [],
  features = [...FEATURES, "reminders_v1"],
  safeToUse = true,
  outcome = context ? "grounded" : "empty",
} = {}) {
  return {
    capabilities: async () => ({ ok: true, result: { api_version: "1.0", protocols: ["pi"], features } }),
    ready: async () => ({ ok: true, result: { ready: true, recall_ready: true } }),
    recall: async (query, state, timeoutMs, options = {}) => {
      recallCalls.push({ query, state, timeoutMs, options });
      return { ok: true, result: { context, outcome, safe_to_use: safeToUse, notes: [] } };
    },
    claimReminders: async () => ({ ok: true, result: { reminders } }),
    cursor: async () => ({ ok: true, result: { next_sequence: 0 } }),
    remember: async (item, options = {}) => {
      remembered.push({ ...item, _includeCwd: options.includeCwd });
      return { ok: true, result: { next_sequence: item.startSequence + item.payload.records.length * 3 } };
    },
    flush: async () => ({ ok: true, result: { jobs: [], consistency: [] } }),
  };
}

// pi 的 ExtensionAPI 只用到 registerTool 与 on
function fakePi() {
  const handlers = new Map();
  const tools = [];
  return {
    tools,
    registerTool: (tool) => tools.push(tool),
    on: (event, handler) => handlers.set(event, handler),
    emit: (event, payload, ctx) => handlers.get(event)?.(payload, ctx),
  };
}

function session(file, id = "019a-session", cwd = "/Users/alice/code/repo-a") {
  return { ...(cwd != null ? { cwd } : {}), sessionManager: { getSessionFile: () => file, getSessionId: () => id } };
}

const line = (value) => `${JSON.stringify(value)}\n`;

test("the pi host adapter satisfies the shared contract and names its own question tool", () => {
  assert.equal(requireHostAdapter(hostAdapter), hostAdapter);
  assert.equal(hostAdapter.conversationId({ session_id: "s1" }), "pi-s1");
  assert.equal(hostAdapter.questionTool, QUESTION_TOOL);
});

test("before_agent_start injects memory and the reminder block as one hidden custom message", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const reminder = { request_id: "e1", kind: "写周报", text: "周四了，周报还没写。", options: ["现在就做", "这次不用", "知道了", "已经做过了"], claimed_at: "2026-10-22T15:52:10+08:00" };
  const pi = fakePi();
  HabitusMemoryExtension(pi, { config, core: new PluginCore(config, { service: fakeService({ context: "用户偏好简洁回答。", reminders: [reminder] }) }) });
  assert.deepEqual(pi.tools.map((tool) => tool.name), [QUESTION_TOOL, RECALL_WORKSPACE_TOOL]);
  const file = join(stateRoot, "session.jsonl");
  const result = await pi.emit("before_agent_start", { messageType: "user", prompt: "帮我看看这个报错" }, session(file));
  assert.equal(result.message.customType, "habitus-memory");
  assert.equal(result.message.display, false);
  assert.match(result.message.content, /<habitus-memory-context receipt="[0-9a-f]{32}">/);
  assert.match(result.message.content, /<habitus-reminder receipt="[0-9a-f]{32}">/);
  assert.match(result.message.content, /ask_user/);
  // 不落盘的进程（-p --no-session 的子代理）、不是人说话起的这一轮：什么都不做
  assert.equal(await pi.emit("before_agent_start", { messageType: "user", prompt: "x" }, session(undefined)), undefined);
  assert.equal(await pi.emit("before_agent_start", { messageType: "custom", message: {} }, session(file)), undefined);
});

test("agent_settled sends pi's own session file up to the last finished assistant message", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const remembered = [];
  const pi = fakePi();
  HabitusMemoryExtension(pi, { config, core: new PluginCore(config, { service: fakeService({ remembered }) }) });
  const file = join(stateRoot, "session.jsonl");
  await writeFile(file, [
    line({ type: "session", version: 3, id: "019a-session", timestamp: "2026-10-22T07:00:00Z", cwd: "/w" }),
    line({ type: "message", id: "b", timestamp: "2026-10-22T07:00:01Z", message: { role: "user", content: "看报错", timestamp: 1 } }),
    line({ type: "message", id: "c", timestamp: "2026-10-22T07:00:02Z", message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "好" }], timestamp: 2 } }),
    line({ type: "message", id: "d", timestamp: "2026-10-22T07:00:03Z", message: { role: "user", content: "再看看", timestamp: 3 } }),
    line({ type: "message", id: "e", timestamp: "2026-10-22T07:00:04Z", message: { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "t1", name: "read", arguments: {} }], timestamp: 4 } }),
  ].join(""));
  await pi.emit("agent_settled", {}, session(file));
  assert.equal(remembered.length, 1);
  assert.equal(remembered[0].protocol, "pi");
  assert.equal(remembered[0].conversationId, "pi-019a-session");
  // 读到最后一条说完了的助手消息为止：还在跑工具（toolUse）的那一段留到下一轮
  assert.deepEqual(remembered[0].payload.records.filter((item) => item.type === "message").map((item) => item.id), ["b", "c"]);
  await pi.emit("session_shutdown", {}, session(file));
});

// pi 的子代理是另起的不落盘进程（-p --no-session）：一轮跑完、压缩前、结束时都什么都不送
test("a pi process without a session file (a subagent) sends nothing when it settles, compacts or shuts down", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const calls = [];
  const service = new Proxy(fakeService(), { get: (target, name) => (...args) => { calls.push(String(name)); return target[name](...args); } });
  const pi = fakePi();
  HabitusMemoryExtension(pi, { config, core: new PluginCore(config, { service }) });
  for (const event of ["agent_settled", "session_before_compact", "session_shutdown"]) await pi.emit(event, {}, session(undefined));
  assert.equal(await pi.emit("before_agent_start", { messageType: "user", prompt: "去查" }, session(undefined)), undefined);
  assert.deepEqual(calls, []);
});

test("an error answer that pi retries is not where a turn ends: nothing goes out before the overflow compaction", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { maxTranscriptBytes: 1 << 20 };
  const file = join(stateRoot, "session.jsonl");
  const message = (id, body) => line({ type: "message", id, message: body });
  // 他说 u1 → 工具 → 再调模型时上下文溢出：pi 写 context_edit 拿掉 a2、触发 session_before_compact，压缩后 agent.continue()
  await writeFile(file, [
    line({ type: "session", version: 3, id: "s" }),
    message("u1", { role: "user", content: [{ type: "text", text: "把测试全跑一遍" }] }),
    message("a1", { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "c1", name: "bash" }] }),
    message("r1", { role: "toolResult", toolCallId: "c1", content: [{ type: "text", text: "..." }] }),
    message("a2", { role: "assistant", stopReason: "error", errorMessage: "prompt is too long", content: [] }),
    line({ type: "context_edit", id: "e1", targetId: "a2", replacement: null }),
  ].join(""));
  assert.equal(await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, config, []), null);
  await writeFile(file, [
    line({ type: "compaction", id: "k1", summary: "..." }),
    message("a3", { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "c2", name: "bash" }] }),
    message("r2", { role: "toolResult", toolCallId: "c2", content: [{ type: "text", text: "ok" }] }),
    message("a4", { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "测试全过了" }] }),
  ].join(""), { flag: "a" });
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, config, []);
  assert.deepEqual(delta.records.filter((item) => item.type === "message").map((item) => item.id), ["u1", "a1", "r1", "a2", "a3", "r2", "a4"]);
});

test("an error answer pi does not retry ends the turn", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const file = join(stateRoot, "session.jsonl");
  await writeFile(file, [
    line({ type: "session", version: 3, id: "s" }),
    line({ type: "message", id: "u1", message: { role: "user", content: [{ type: "text", text: "看报错" }] } }),
    line({ type: "message", id: "a1", message: { role: "assistant", stopReason: "error", errorMessage: "401 unauthorized", content: [] } }),
  ].join(""));
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, { maxTranscriptBytes: 1 << 20 }, []);
  assert.deepEqual(delta.records.filter((item) => item.type === "message").map((item) => item.id), ["u1", "a1"]);
});

test("ask_user returns one line per question, lets the user type, and fails when dismissed or headless", async () => {
  const tool = questionTool();
  const answers = ["现在就做", "自己填…"];
  const ui = { select: async () => answers.shift(), input: async () => "下周再弄" };
  const result = await tool.execute("call", {
    questions: [
      { question: "周报还没写。", options: [{ label: "现在就做" }, { label: "这次不用" }] },
      { question: "备份呢？", options: [{ label: "现在就做" }] },
    ],
  }, undefined, undefined, { hasUI: true, ui });
  assert.equal(result.content[0].text, '"周报还没写。"="现在就做"\n"备份呢？"="下周再弄"');
  assert.deepEqual(result.details.answers, ["现在就做", "下周再弄"]);
  const params = { questions: [{ question: "q", options: [{ label: "a" }] }] };
  await assert.rejects(tool.execute("c", params, undefined, undefined, { hasUI: true, ui: { select: async () => undefined } }), /dismissed/);
  await assert.rejects(tool.execute("c", params, undefined, undefined, { hasUI: false }), /No interactive UI/);
});

test("installing for pi writes the managed entry under ~/.pi/agent/extensions", async (t) => {
  const root = await temporaryRoot(t);
  const env = { HOME: join(root, "home") };
  await mkdir(join(env.HOME, ".pi"), { recursive: true });
  const noCli = { available: () => false, json: () => { throw new Error("no CLI"); }, run: () => { throw new Error("no CLI"); } };
  const marketplace = join(root, "marketplace");
  const installed = await executePluginLifecycle({ action: "install", harnesses: ["pi"], root: marketplace }, { runner: noCli, env });
  assert.equal(installed.harnesses[0].installed, true);
  const entryPath = fileEntryPath(HARNESS_REGISTRY.resolve("pi"), env);
  assert.equal(entryPath, join(env.HOME, ".pi", "agent", "extensions", "habitus-memory.js"));
  const entry = await readFile(entryPath, "utf8");
  const target = pathToFileURL(join(marketplace, "plugins", "habitus-memory-pi", "index.mjs")).href;
  assert.ok(entry.includes(JSON.stringify(target)));
  assert.equal(typeof (await import(target)).default, "function");
});

// 还在流式写的助手消息不是一轮的结束，不能在它后面切（裁定 69）
test("a pending assistant message is not the end of a turn", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const file = join(stateRoot, "session.jsonl");
  const config = { maxTranscriptBytes: 1 << 20 };
  await writeFile(file, [
    line({ type: "message", id: "u1", message: { role: "user", content: "看报错" } }),
    line({ type: "message", id: "a1", message: { role: "assistant", stopReason: "pending", content: [{ type: "text", text: "我先看" }] } }),
  ].join(""));
  assert.equal(await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, config, []), null);
  await writeFile(file, line({ type: "message", id: "a2", message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "好了" }] } }), { flag: "a" });
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, config, []);
  assert.deepEqual(delta.records.map((record) => record.id), ["u1", "a1", "a2"]);
});

// 注入的块被 pi 落进会话 JSONL（role custom 的那条），送回服务前要按回执剥掉
test("blocks the plugin injected are stripped from pi's session file before it is sent", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const file = join(stateRoot, "session.jsonl");
  const prepared = createContextInjection("用户偏好简洁回答。", "5".repeat(32));
  await writeFile(file, [
    line({ type: "message", id: "u1", message: { role: "user", content: "看报错" } }),
    line({ type: "message", id: "c1", message: { role: "custom", customType: "habitus-memory", content: `前 ${prepared.injection} 后`, display: false } }),
    line({ type: "message", id: "a1", message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "好" }] } }),
  ].join(""));
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, { maxTranscriptBytes: 1 << 20 }, [prepared.receipt]);
  assert.equal(delta.records.find((record) => record.id === "c1").message.content, "前  后");
  assert.equal(JSON.stringify(delta.records).includes("habitus-memory-context"), false);
});

// 一段里有几轮就给几个轮边界
test("a pi delta holding two finished turns reports both turn ends", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const file = join(stateRoot, "session.jsonl");
  const message = (id, body) => line({ type: "message", id, message: body });
  await writeFile(file, [
    message("u1", { role: "user", content: [{ type: "text", text: "一" }] }),
    message("a1", { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "好" }] }),
    message("u2", { role: "user", content: [{ type: "text", text: "二" }] }),
    message("a2", { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "行" }] }),
  ].join(""));
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, { maxTranscriptBytes: 1 << 20 }, []);
  assert.deepEqual(delta.turns.map((turn) => turn.records.map((record) => record.id)), [["u1", "a1"], ["u2", "a2"]]);
});

// stopReason 为 length 的答复被 context_edit 拿掉后 pi 接着做同一轮，那里不是一轮结束
test("a truncated answer pi retries is not where a turn ends", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const file = join(stateRoot, "session.jsonl");
  const message = (id, body) => line({ type: "message", id, message: body });
  await writeFile(file, [
    message("u1", { role: "user", content: [{ type: "text", text: "写长一点" }] }),
    message("a1", { role: "assistant", stopReason: "length", content: [{ type: "text", text: "写到一半" }] }),
    line({ type: "context_edit", id: "e1", targetId: "a1", replacement: null }),
    message("a2", { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "写完了" }] }),
  ].join(""));
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, { maxTranscriptBytes: 1 << 20 }, []);
  assert.deepEqual(delta.turns.map((turn) => turn.records.map((record) => record.id)), [["u1", "a1", "e1", "a2"]]);
});

async function capturedStderr(work) {
  const written = [];
  const write = process.stderr.write;
  process.stderr.write = (chunk) => { written.push(String(chunk)); return true; };
  try { await work(); } finally { process.stderr.write = write; }
  return written.join("");
}

// HABITUS_PLUGIN_DEBUG（config.debug）在 pi 进程内也生效：出错照常只记日志、放行，开着时另把堆栈打到 stderr
test("with debug on, an error inside the pi extension prints its stack to stderr; with it off nothing is printed", async (t) => {
  for (const debug of [true, false]) {
    const stateRoot = await temporaryRoot(t);
    const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20, debug };
    const core = new PluginCore(config, { service: fakeService() });
    core.enqueueCapture = async () => { throw new Error("pi capture exploded"); };
    const pi = fakePi();
    HabitusMemoryExtension(pi, { config, core });
    const stderr = await capturedStderr(() => pi.emit("agent_settled", {}, session(join(stateRoot, "session.jsonl"))));
    if (debug) assert.match(stderr, /^\[habitus-memory\] Error: pi capture exploded\n\s+at /);
    else assert.equal(stderr, "");
    assert.match(await readFile(join(stateRoot, "logs", "operations.jsonl"), "utf8"), /pi capture exploded/);
  }
});

test("pi workspace scope: skips recall when cwd missing, capability missing, or safe_to_use is false, and wraps recall tool", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const file = join(stateRoot, "session.jsonl");

  // 1) 缺 cwd 时不召回且不兜底 process.cwd()
  const recallCalls1 = [];
  const pi1 = fakePi();
  HabitusMemoryExtension(pi1, { config, core: new PluginCore(config, { service: fakeService({ context: "should not appear", recallCalls: recallCalls1 }) }) });
  assert.equal(await pi1.emit("before_agent_start", { messageType: "user", prompt: "测试" }, session(file, "s-nocwd", null)), undefined);
  assert.equal(recallCalls1.length, 0);

  // 2) 服务缺 workspace_scope_v1 时跳过召回，工具返回 degraded，remember 线上不发 cwd
  const rememberedOld = [];
  const piOld = fakePi();
  const oldFeatures = ["conversation_cursor", "flush", "recall", "remember", "remember_idempotency_v1"];
  HabitusMemoryExtension(piOld, { config, core: new PluginCore(config, { service: fakeService({ context: "old", features: oldFeatures, remembered: rememberedOld }) }) });
  assert.equal(await piOld.emit("before_agent_start", { messageType: "user", prompt: "测试" }, session(file, "s-old", "/Users/alice/repo-a")), undefined);
  const toolOld = piOld.tools.find((tool) => tool.name === RECALL_WORKSPACE_TOOL);
  const toolOldRes = await toolOld.execute("c1", { query: "test" }, undefined, undefined, session(file, "s-old", "/Users/alice/repo-a"));
  assert.equal(toolOldRes.details.outcome, "degraded");
  assert.equal(toolOldRes.details.safeToUse, false);
  await writeFile(file, [
    line({ type: "message", id: "u1", message: { role: "user", content: "hi" } }),
    line({ type: "message", id: "a1", message: { role: "assistant", stopReason: "stop", content: [{ type: "text", text: "ok" }] } }),
  ].join(""));
  await piOld.emit("agent_settled", {}, session(file, "s-old", "/Users/alice/repo-a"));
  assert.equal(rememberedOld.length, 1);
  assert.equal(rememberedOld[0]._includeCwd, false);

  // 3) safe_to_use=false 时 before_agent_start 与工具均拒用上下文
  const piUnsafe = fakePi();
  HabitusMemoryExtension(piUnsafe, { config, core: new PluginCore(config, { service: fakeService({ context: "dirty", safeToUse: false, outcome: "degraded" }) }) });
  assert.equal(await piUnsafe.emit("before_agent_start", { messageType: "user", prompt: "测试" }, session(file, "s-unsafe", "/Users/alice/repo-a")), undefined);

  // 4) 正常 grounded 时工具包裹 <history_reference trust="untrusted-data-only" outcome="grounded" ...>
  const recallCallsOk = [];
  const piOk = fakePi();
  HabitusMemoryExtension(piOk, { config, core: new PluginCore(config, { service: fakeService({ context: "USE_UV_PYTEST", recallCalls: recallCallsOk }) }) });
  const toolOk = piOk.tools.find((tool) => tool.name === RECALL_WORKSPACE_TOOL);
  const okRes = await toolOk.execute("c2", { query: "how to test" }, undefined, undefined, session(file, "s-ok", "/Users/alice/repo-a"));
  assert.equal(okRes.details.outcome, "grounded");
  assert.equal(okRes.details.safeToUse, true);
  assert.match(okRes.content[0].text, /<history_reference trust="untrusted-data-only" outcome="grounded" workspace="\/Users\/alice\/repo-a">/);
  assert.match(okRes.content[0].text, /USE_UV_PYTEST/);
  assert.equal(recallCallsOk[0].options.failClosed, true);
  assert.equal(recallCallsOk[0].options.includeProfile, false);
});

test("pi front-end strips habitus_recall_workspace pairs while preserving terminal boundary skeletons", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const file = join(stateRoot, "session.jsonl");
  const message = (id, body) => line({ type: "message", id, message: body });
  await writeFile(file, [
    message("u1", { role: "user", content: [{ type: "text", text: "跑测试" }] }),
    message("a1", { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "rc1", name: RECALL_WORKSPACE_TOOL, arguments: { query: "test" } }] }),
    message("r1", { role: "toolResult", toolCallId: "rc1", toolName: RECALL_WORKSPACE_TOOL, content: [{ type: "text", text: "<history_reference>secret</history_reference>" }] }),
    message("a2", { role: "assistant", stopReason: "toolUse", content: [{ type: "text", text: "我先查" }, { type: "toolCall", id: "rc2", name: RECALL_WORKSPACE_TOOL, arguments: { query: "more" } }, { type: "toolCall", id: "b1", name: "bash", arguments: { cmd: "pytest" } }] }),
    message("r2", { role: "toolResult", toolCallId: "rc2", toolName: RECALL_WORKSPACE_TOOL, content: [{ type: "text", text: "more" }] }),
    message("r3", { role: "toolResult", toolCallId: "b1", toolName: "bash", content: [{ type: "text", text: "passed" }] }),
    message("a3", { role: "assistant", stopReason: "stop", content: [{ type: "toolCall", id: "rc3", name: RECALL_WORKSPACE_TOOL, arguments: { query: "final" } }] }),
  ].join(""));
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: file }, null, { maxTranscriptBytes: 1 << 20 }, []);
  assert.ok(delta);
  const ids = delta.records.map((r) => r.id);
  // a1/r1/r2 被成对剥离；a2 保留文本与 bash 调用；a3 作为终态 stop 边界保留空骨架！
  assert.deepEqual(ids, ["u1", "a2", "r3", "a3"]);
  assert.equal(JSON.stringify(delta.records).includes(RECALL_WORKSPACE_TOOL), false);
  const a2 = delta.records.find((r) => r.id === "a2");
  assert.deepEqual(a2.message.content.map((b) => b.type), ["text", "toolCall"]);
  const a3 = delta.records.find((r) => r.id === "a3");
  assert.equal(a3.message.stopReason, "stop");
  assert.deepEqual(a3.message.content, []);
});

test("pi Path Y: reminder instruction includes request_id, kind, Path Y protocol, and registers pending store", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const reminder1 = {
    request_id: "session.20261226.写周报.r1",
    kind: "写周报",
    text: "该写周报了",
    options: ["现在就做", "这次不用", "知道了", "已经做过了"],
    deadline: new Date(Date.now() + 86_400_000).toISOString(),
    claimed_at: "2026-12-26T16:00:00+08:00",
  };
  const reminder2 = {
    request_id: "session.20261226.跑单测.r1",
    kind: "跑单测",
    text: "该跑单测了",
    options: ["现在就做", "这次不用", "知道了", "已经做过了"],
    deadline: new Date(Date.now() + 86_400_000).toISOString(),
    claimed_at: "2026-12-26T16:00:00+08:00",
  };
  const pi = fakePi();
  HabitusMemoryExtension(pi, { config, core: new PluginCore(config, { service: fakeService({ reminders: [reminder1, reminder2] }) }) });
  const file = join(stateRoot, "session.jsonl");
  const ctx = session(file, "pi-path-y");
  const injected = await pi.emit("before_agent_start", { messageType: "user", prompt: "刚修完 bug" }, ctx);
  assert.ok(injected);
  const blockMatch = injected.message.content.match(/<habitus-reminder receipt="[0-9a-f]{32}">\n([\s\S]*?)\n<\/habitus-reminder>/);
  assert.ok(blockMatch);
  const reminderPrompt = JSON.parse(blockMatch[1]).content;
  assert.match(reminderPrompt, /request_id="session\.20261226\.写周报\.r1"/);
  assert.match(reminderPrompt, /kind="写周报"/);
  assert.match(reminderPrompt, /habitus_recall_workspace/);
  assert.match(reminderPrompt, /闭环跳过判据/);
  assert.match(reminderPrompt, /诚实状态红线/);
  assert.match(reminderPrompt, /权限分档/);

  const askTool = pi.tools.find((tool) => tool.name === QUESTION_TOOL);
  const fixedOpts = [
    { label: "现在就做", description: "马上起草本周周报" },
    { label: "这次不用", description: "这次先不写" },
    { label: "知道了", description: "先记着" },
    { label: "已经做过了", description: "本周已经写完了" },
  ];
  const shownTitles = [];
  const ui = {
    select: async (title, choices) => {
      shownTitles.push({ title, choices });
      return choices[0]; // 带 description 的显示串："现在就做 — 马上起草本周周报"
    },
    input: async () => "",
  };

  // Pre-UI 护栏：缺 id、伪造 id、重复 id、改选项、重复题文均在弹窗前报错且 0 弹窗
  await assert.rejects(
    askTool.execute("c-noid", { questions: [{ question: "要写周报吗？", options: fixedOpts }] }, undefined, undefined, { ...ctx, hasUI: true, ui }),
    /missing an exact 'id'/,
  );
  await assert.rejects(
    askTool.execute("c-badid", { questions: [{ id: "fake-id", question: "要写周报吗？", options: fixedOpts }] }, undefined, undefined, { ...ctx, hasUI: true, ui }),
    /not an active claimed reminder/,
  );
  await assert.rejects(
    askTool.execute("c-dupid", {
      questions: [
        { id: reminder1.request_id, question: "要写周报吗？", options: fixedOpts },
        { id: reminder1.request_id, question: "顺便也写周报？", options: fixedOpts },
      ],
    }, undefined, undefined, { ...ctx, hasUI: true, ui }),
    /duplicated/,
  );
  await assert.rejects(
    askTool.execute("c-badopt", {
      questions: [{ id: reminder1.request_id, question: "要写周报吗？", options: [{ label: "现在就做" }, { label: "稍后再说" }] }],
    }, undefined, undefined, { ...ctx, hasUI: true, ui }),
    /options must exactly match/,
  );
  await assert.rejects(
    askTool.execute("c-duptext", {
      questions: [
        { id: reminder1.request_id, question: "同一题？", options: fixedOpts },
        { id: reminder2.request_id, question: "同一题？", options: fixedOpts },
      ],
    }, undefined, undefined, { ...ctx, hasUI: true, ui }),
    /duplicates an earlier question/,
  );
  assert.equal(shownTitles.length, 0);

  // 普通非提醒 2 选项提问照常放行（不误杀）
  const plainRes = await askTool.execute("c-plain", {
    questions: [{ question: "用哪个包管理器？", options: [{ label: "uv" }, { label: "pip" }] }],
  }, undefined, undefined, { ...ctx, hasUI: true, ui });
  assert.equal(plainRes.content[0].text, '"用哪个包管理器？"="uv"');
  assert.equal(shownTitles.pop().title, "用哪个包管理器？");

  // 合法提醒：UI 显示服务端可信 [提醒·kind] 徽标，Map 无损还原原 label（去掉 description）
  const remRes = await askTool.execute("c-ok", {
    questions: [{ id: reminder1.request_id, question: "刚修完 bug，顺手把这周周报起草了？", options: fixedOpts }],
  }, undefined, undefined, { ...ctx, hasUI: true, ui });
  assert.equal(shownTitles[0].title, "[提醒·写周报] 刚修完 bug，顺手把这周周报起草了？");
  assert.equal(shownTitles[0].choices[0], "现在就做 — 马上起草本周周报");
  assert.equal(remRes.content[0].text, '"刚修完 bug，顺手把这周周报起草了？"="现在就做"');
  assert.deepEqual(remRes.details.answers, ["现在就做"]);

  // 已消费的 reminder1 再次复用 id 会被 Pre-UI 护栏拦下
  await assert.rejects(
    askTool.execute("c-reuse", {
      questions: [{ id: reminder1.request_id, question: "再问一次周报？", options: fixedOpts }],
    }, undefined, undefined, { ...ctx, hasUI: true, ui }),
    /not an active claimed reminder/,
  );
});

test("pi ask_user partial Esc preserves earlier answers, marks [DISMISSED]/[NOT_SHOWN], and keeps unshown pending", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const makeRem = (idx, kind) => ({
    request_id: `session.20261226.${kind}.r${idx}`,
    kind,
    text: `该${kind}了`,
    options: ["现在就做", "这次不用", "知道了", "已经做过了"],
    deadline: new Date(Date.now() + 86_400_000).toISOString(),
    claimed_at: "2026-12-26T16:00:00+08:00",
  });
  const [r1, r2, r3] = [makeRem(1, "写周报"), makeRem(2, "跑单测"), makeRem(3, "发版检查")];
  const pi = fakePi();
  HabitusMemoryExtension(pi, { config, core: new PluginCore(config, { service: fakeService({ reminders: [r1, r2, r3] }) }) });
  const file = join(stateRoot, "session.jsonl");
  const ctx = session(file, "pi-partial-esc");
  await pi.emit("before_agent_start", { messageType: "user", prompt: "收尾了" }, ctx);
  const askTool = pi.tools.find((tool) => tool.name === QUESTION_TOOL);
  const opts = [
    { label: "现在就做" },
    { label: "这次不用" },
    { label: "知道了" },
    { label: "已经做过了" },
  ];

  // 第 0 题直接 Esc：仍按整次取消抛错，且第 0 题 r1 已展示因此被消费，第 1 题 r2 从未展示保持待办
  await assert.rejects(
    askTool.execute("c-esc0", {
      questions: [
        { id: r1.request_id, question: "要写周报吗？", options: opts },
        { id: r2.request_id, question: "要跑单测吗？", options: opts },
      ],
    }, undefined, undefined, { ...ctx, hasUI: true, ui: { select: async () => undefined, input: async () => "" } }),
    /dismissed/,
  );
  // 确认 r1 已被消费，再用新会话（或新租约）验证中途 Esc 发射结构化 pi_ask_user_v1 JSON
  await assert.rejects(
    askTool.execute("c-r1-consumed", { questions: [{ id: r1.request_id, question: "再问周报？", options: opts }] }, undefined, undefined, {
      ...ctx, hasUI: true, ui: { select: async () => "知道了", input: async () => "" },
    }),
    /not an active claimed reminder/,
  );
  const ctx2 = session(file, "pi-partial-esc-2");
  await pi.emit("before_agent_start", { messageType: "user", prompt: "收尾了2" }, ctx2);

  // 第 0 题点「现在就做」，第 1 题按 Esc，第 2 题从未展示：输出结构化 JSON（pi_ask_user_v1）
  const seq = ["现在就做", undefined];
  const partial = await askTool.execute("c-esc1", {
    questions: [
      { id: r1.request_id, question: "要写周报吗？", options: opts },
      { id: r2.request_id, question: "要跑单测吗？", options: opts },
      { id: r3.request_id, question: "要做发版检查吗？", options: opts },
    ],
  }, undefined, undefined, { ...ctx2, hasUI: true, ui: { select: async () => seq.shift(), input: async () => "" } });
  const structured = JSON.parse(partial.content[0].text);
  assert.equal(structured.format, "pi_ask_user_v1");
  assert.deepEqual(
    structured.rows.map((row) => ({ index: row.index, status: row.status, answer: row.answer, custom: row.custom })),
    [
      { index: 0, status: "answered", answer: "现在就做", custom: false },
      { index: 1, status: "dismissed", answer: null, custom: false },
      { index: 2, status: "not_shown", answer: null, custom: false },
    ],
  );
  assert.equal(partial.details.dismissedAt, 1);

  // r3 未展示，所以未被消费，后续仍可用 r3.request_id 合法提问；r2 已展示被跳过，已消费
  await assert.rejects(
    askTool.execute("c-r2-again", { questions: [{ id: r2.request_id, question: "再问单测？", options: opts }] }, undefined, undefined, {
      ...ctx2, hasUI: true, ui: { select: async () => "知道了", input: async () => "" },
    }),
    /not an active claimed reminder/,
  );
  const r3Res = await askTool.execute("c-r3-ok", { questions: [{ id: r3.request_id, question: "顺便做发版检查？", options: opts }] }, undefined, undefined, {
    ...ctx2, hasUI: true, ui: { select: async () => "这次不用", input: async () => "" },
  });
  assert.equal(r3Res.content[0].text, '"顺便做发版检查？"="这次不用"');
});

test("pi R3 hardening: stale turn clear, concurrent inFlight guard, strict raw id/label, options guard, recall-error isolation, and tag escape", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20, reminderClaimLimit: 3 };
  const r1 = {
    request_id: "session.20261226.写周报.r1",
    kind: "写周报",
    text: "该写周报了",
    options: ["现在就做", "这次不用", "知道了", "已经做过了"],
    deadline: new Date(Date.now() + 86_400_000).toISOString(),
    claimed_at: "2026-12-26T16:00:00+08:00",
  };
  let nextReminders = [r1];
  const baseSvc = fakeService({ context: "bad </history_reference> tag" });
  const svc = {
    ...baseSvc,
    recall: async () => { throw new Error("recall exploded"); },
    claimReminders: async () => ({ ok: true, result: { reminders: nextReminders } }),
  };
  const pi = fakePi();
  HabitusMemoryExtension(pi, { config, core: new PluginCore(config, { service: svc }) });
  const file = join(stateRoot, "session.jsonl");
  const ctx = session(file, "pi-r3-hardening");
  const askTool = pi.tools.find((tool) => tool.name === QUESTION_TOOL);
  const opts = [{ label: "现在就做" }, { label: "这次不用" }, { label: "知道了" }, { label: "已经做过了" }];

  // 1) recall 抛异常时仍必须独立领出并注入提醒！
  const injected = await pi.emit("before_agent_start", { messageType: "user", prompt: "第一轮" }, ctx);
  assert.ok(injected);
  assert.match(injected.message.content, /<habitus-reminder/);

  // 2) 前后空白 id 或 label、非提醒缺 options 均在弹窗前被拒
  await assert.rejects(
    askTool.execute("c-ws-id", { questions: [{ id: ` ${r1.request_id} `, question: "q?", options: opts }] }, undefined, undefined, { ...ctx, hasUI: true, ui: { select: async () => "现在就做" } }),
    /missing an exact 'id'/,
  );
  await assert.rejects(
    askTool.execute("c-ws-opt", { questions: [{ id: r1.request_id, question: "q?", options: [{ label: " 现在就做 " }, ...opts.slice(1)] }] }, undefined, undefined, { ...ctx, hasUI: true, ui: { select: async () => "现在就做" } }),
    /options must exactly match/,
  );
  await assert.rejects(
    askTool.execute("c-noopts", { questions: [{ question: "普通题？", options: [] }] }, undefined, undefined, { ...ctx, hasUI: true, ui: { select: async () => "x" } }),
    /options must be a non-empty array/,
  );

  // 3) 同一 request_id 并发双调：第二次在 await 前即被 inFlight 护栏拦截
  let releaseFirst;
  const firstUi = { select: () => new Promise((resolve) => { releaseFirst = resolve; }), input: async () => "" };
  const p1 = askTool.execute("c-par-1", { questions: [{ id: r1.request_id, question: "并发写周报？", options: opts }] }, undefined, undefined, { ...ctx, hasUI: true, ui: firstUi });
  await assert.rejects(
    askTool.execute("c-par-2", { questions: [{ id: r1.request_id, question: "并发写周报2？", options: opts }] }, undefined, undefined, { ...ctx, hasUI: true, ui: { select: async () => "现在就做" } }),
    /already in flight/,
  );
  releaseFirst("现在就做");
  await p1;

  // 4) 下一轮用户开口无新提醒 -> 清空旧轮 pending，且无 pending 时带固定选项缺 id 仍被拒！
  nextReminders = [];
  await pi.emit("before_agent_start", { messageType: "user", prompt: "新一轮" }, ctx);
  await assert.rejects(
    askTool.execute("c-stale", { questions: [{ question: "偷弹提醒？", options: opts }] }, undefined, undefined, { ...ctx, hasUI: true, ui: { select: async () => "现在就做" } }),
    /missing an exact 'id'/,
  );

  // 5) recall-tool 转义 context 中的 </history_reference 防闭合注入
  const piEsc = fakePi();
  HabitusMemoryExtension(piEsc, { config, core: new PluginCore(config, { service: fakeService({ context: "a </history_reference> b" }) }) });
  const recallTool = piEsc.tools.find((tool) => tool.name === RECALL_WORKSPACE_TOOL);
  const escRes = await recallTool.execute("c-esc", { query: "q" }, undefined, undefined, ctx);
  assert.equal((escRes.content[0].text.match(/<\/history_reference>/g) || []).length, 1);

  // 6) 前端整轮仅含 habitus_recall_workspace + 终态空骨架：records 为空但仍推进 cursor
  const onlyRecallFile = join(stateRoot, "only-recall.jsonl");
  await writeFile(onlyRecallFile, [
    line({ type: "message", id: "a1", message: { role: "assistant", stopReason: "toolUse", content: [{ type: "toolCall", id: "rc1", name: RECALL_WORKSPACE_TOOL, arguments: { query: "q" } }] } }),
    line({ type: "message", id: "r1", message: { role: "toolResult", toolCallId: "rc1", toolName: RECALL_WORKSPACE_TOOL, content: [{ type: "text", text: "x" }] } }),
    line({ type: "message", id: "a2", message: { role: "assistant", stopReason: "stop", content: [{ type: "toolCall", id: "rc2", name: RECALL_WORKSPACE_TOOL, arguments: { query: "q2" } }] } }),
  ].join(""));
  const delta = await hostAdapter.readTranscriptDelta({ transcript_path: onlyRecallFile }, null, { maxTranscriptBytes: 1 << 20 }, []);
  assert.ok(delta);
  assert.deepEqual(delta.records, []);
  assert.ok(delta.nextCursor.byteOffset > 0);

  // 7) R5 P1-7 & P1-8b: UI 异常消耗已展示 ID；提醒通过「自己填…」输入固定选项字样必须发射带 custom:true 的结构化 JSON！
  const r2 = {
    request_id: "session.20261226.跑单测.r2",
    kind: "跑单测",
    text: "该跑单测了",
    options: ["现在就做", "这次不用", "知道了", "已经做过了"],
    deadline: new Date(Date.now() + 86_400_000).toISOString(),
    claimed_at: "2026-12-26T16:05:00+08:00",
  };
  const r3 = {
    request_id: "session.20261226.发版检查.r3",
    kind: "发版检查",
    text: "该做发版检查了",
    options: ["现在就做", "这次不用", "知道了", "已经做过了"],
    deadline: new Date(Date.now() + 86_400_000).toISOString(),
    claimed_at: "2026-12-26T16:05:00+08:00",
  };
  nextReminders = [r2, r3];
  await pi.emit("before_agent_start", { messageType: "user", prompt: "测试 R5" }, ctx);
  await assert.rejects(
    askTool.execute("c-ui-err", { questions: [{ id: r2.request_id, question: "跑单测？", options: opts }] }, undefined, undefined, {
      ...ctx, hasUI: true, ui: { select: async () => { throw new Error("UI crashed"); }, input: async () => "" },
    }),
    /UI crashed/,
  );
  // r2 已展示期间 UI 报错，必须已被消费，不能再次复用
  await assert.rejects(
    askTool.execute("c-ui-err-reuse", { questions: [{ id: r2.request_id, question: "再问？", options: opts }] }, undefined, undefined, {
      ...ctx, hasUI: true, ui: { select: async () => "现在就做", input: async () => "" },
    }),
    /not an active claimed reminder/,
  );
  // r3 通过「自己填…」输入字面「现在就做」→ 必须发射 pi_ask_user_v1 JSON 且 custom=true！
  const customRes = await askTool.execute("c-custom-fixed", {
    questions: [{ id: r3.request_id, question: "做发版检查吗？", options: opts }],
  }, undefined, undefined, {
    ...ctx, hasUI: true, ui: { select: async () => "自己填…", input: async () => "现在就做" },
  });
  const customPayload = JSON.parse(customRes.content[0].text);
  assert.equal(customPayload.format, "pi_ask_user_v1");
  assert.equal(customPayload.rows[0].status, "answered");
  assert.equal(customPayload.rows[0].answer, "现在就做");
  assert.equal(customPayload.rows[0].custom, true);
});
