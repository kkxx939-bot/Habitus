import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import * as zlib from "node:zlib";

import { createDshAdapter } from "../../habitus-memory-dsh/scripts/host-adapter.mjs";
import { decodeLog, encodeSegment, mirrorEvents, readHeaderFromFile, readSessionHeader, readSessionLog } from "../../habitus-memory-dsh/scripts/session-log.mjs";
import { executePluginLifecycle } from "../../install-memory-plugin.mjs";
import { createContextInjection, promptInjection } from "../lib/hook-runner.mjs";
import { requireHostAdapter } from "../lib/host-adapter.mjs";
import { patchFilePath } from "../../registrations.mjs";
import { HARNESS_REGISTRY } from "../../harnesses.mjs";

async function temporaryRoot(t) {
  const root = await mkdtemp(join(tmpdir(), "habitus-dsh-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

const line = (value) => `${JSON.stringify(value)}\n`;
const header = (id, extra = {}) => ({ id, createdAt: "2026-10-22T07:00:00Z", cwd: "/w", ...extra });
const event = (seq, type, data = {}) => ({ type, seq, time: 1792998000000 + seq, data });

test("session ids are escaped the way dsh names their directories", () => {
  assert.equal(encodeSegment("session-019a_x.y"), "session-019a_x.y");
  assert.equal(encodeSegment("a/b~c"), "a~002Fb~007Ec");
  assert.equal(encodeSegment(".."), "~002E~002E");
});

test("the newest generation is decoded across zstd frames and a torn last frame keeps its complete lines", { skip: !zlib.zstdCompressSync && "Node without zstd" }, async (t) => {
  const home = await temporaryRoot(t);
  const directory = join(home, "sessions", "--w--", encodeSegment("s1"));
  await mkdir(directory, { recursive: true });
  // 旧一代与当前一代并存：取版本号最高的
  await writeFile(join(directory, "session.v1.jsonl"), line(header("s1")));
  const frames = Buffer.concat([
    zlib.zstdCompressSync(Buffer.from(line(header("s1")) + line(event(1, "turn/start")))),
    zlib.zstdCompressSync(Buffer.from(line(event(2, "user/message")) + line(event(3, "turn/end")))),
  ]);
  await writeFile(join(directory, "session.v3.jsonl.zstd"), frames);
  const { header: read, events } = await readSessionLog("s1", { DSH_HOME: home });
  assert.equal(read.id, "s1");
  assert.deepEqual(events.map((item) => item.seq), [1, 2, 3]);
  const torn = Buffer.concat([zlib.zstdCompressSync(Buffer.from(line(event(1, "turn/start")))), Buffer.from([0x28, 0xb5, 0x2f, 0xfd, 0x00])]);
  assert.deepEqual(decodeLog(torn, true).map((item) => item.seq), [1]);
  assert.deepEqual(await readSessionLog("missing", { DSH_HOME: home }), { header: null, events: [] });
  // dsh 写的帧带校验和；一批事件大时一帧里有好几个块
  const checksummed = { params: { [zlib.constants.ZSTD_c_checksumFlag]: 1 } };
  const big = Array.from({ length: 4000 }, (_, index) => line(event(index + 10, "assistant/message", { text: `段落 ${index} ${"字".repeat(40)}` }))).join("");
  const mixed = Buffer.concat([zlib.zstdCompressSync(Buffer.from(line(event(1, "turn/start"))), checksummed), zlib.zstdCompressSync(Buffer.from(big), checksummed)]);
  const decoded = decodeLog(mixed, true);
  assert.equal(decoded.length, 4001);
  assert.equal(decoded.at(-1).seq, 4009);
});

test("the local mirror only appends events past the last mirrored seq", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const first = await mirrorEvents(stateRoot, "s1", [event(1, "a"), event(2, "b")]);
  const again = await mirrorEvents(stateRoot, "s1", [event(1, "a"), event(2, "b"), event(3, "c")]);
  assert.equal(first.appended, 2);
  assert.equal(again.appended, 1);
  const seqs = (await readFile(first.path, "utf8")).trim().split("\n").map((value) => JSON.parse(value).seq);
  assert.deepEqual(seqs, [1, 2, 3]);
});

test("a torn last line in the mirror is cut before appending, so the session stays readable", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const events = [event(1, "turn/start"), event(2, "user/message"), event(3, "turn/end"), event(4, "turn/start"), event(5, "user/message"), event(6, "turn/end")];
  const adapter = createDshAdapter({ readLog: async () => ({ header: header("torn"), events }) });
  const { path } = await mirrorEvents(stateRoot, "torn", events.slice(0, 3), header("torn"));
  await writeFile(path, `${await readFile(path, "utf8")}${JSON.stringify(events[3]).slice(0, 20)}`);
  const stop = await adapter.prepareInput({ session_id: "torn", transcript_path: "" }, config, "stop");
  const delta = await adapter.readTranscriptDelta(stop, null, config, []);
  assert.equal(delta.records[0].type, "session");
  assert.equal(delta.records[0].cwd, "/w");
  assert.equal(delta.records.filter((item) => Number.isFinite(item.seq)).length, 6);
  const lines = (await readFile(path, "utf8")).trim().split("\n").map((value) => JSON.parse(value));
  assert.equal(lines.filter((item) => item.type === "session").length, 1);
  assert.deepEqual(lines.filter((item) => Number.isFinite(item.seq)).map((item) => item.seq), [1, 2, 3, 4, 5, 6]);
});

test("the dsh adapter mirrors on capture, recognises subagent sessions and skips their prompts", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const logs = {
    main: { header: header("main"), events: [event(1, "user/message"), event(2, "turn/end")] },
    child: { header: header("child", { parentSession: "main", origin: "subagent" }), events: [] },
  };
  const adapter = createDshAdapter({ readLog: async (id) => logs[id] });
  assert.equal(requireHostAdapter(adapter), adapter);
  const stop = await adapter.prepareInput({ session_id: "main", transcript_path: "" }, config, "stop");
  assert.ok(stop.transcript_path.endsWith(".jsonl"));
  const mirrored = (await readFile(stop.transcript_path, "utf8")).trim().split("\n").map((item) => JSON.parse(item));
  assert.equal(mirrored.length, 3);
  assert.equal(mirrored[0].type, "session");
  assert.equal(mirrored[0].cwd, "/w");
  assert.deepEqual(mirrored.slice(1).map((item) => item.seq), [1, 2]);
  assert.equal(adapter.conversationId(stop), "dsh-main");
  const child = await adapter.prepareInput({ session_id: "child", transcript_path: "", prompt: "去查" }, config, "user-prompt");
  assert.equal(adapter.isSubagent(child), true);
  assert.equal(adapter.isSubagent(stop), false);
  const core = { recall: () => assert.fail("a subagent's task prompt is not his words") };
  assert.equal(await promptInjection(core, adapter, child, { config, hook: "user-prompt" }), "");
});

// 子代理的会话不进记忆——Stop 时既不镜像它的日志，也不送（真跑 hook 进程的那一条在 hook-runner.test）
test("a dsh subagent session's log is not mirrored when it stops", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const logs = { child: { header: header("child", { parentSession: "main", origin: "subagent" }), events: [event(1, "user/message"), event(2, "turn/end")] } };
  const adapter = createDshAdapter({ readLog: async (id) => logs[id] });
  const child = await adapter.prepareInput({ session_id: "child", transcript_path: "" }, config, "stop");
  assert.equal(adapter.isSubagent(child), true);
  await assert.rejects(readFile(child.transcript_path, "utf8"), /ENOENT/);
});

test("installing for dsh adds the hooks bridge and a managed entry to the home patch, leaving the rest alone", async (t) => {
  const root = await temporaryRoot(t);
  const env = { HOME: join(root, "home"), DSH_HOME: join(root, "dsh") };
  const definition = HARNESS_REGISTRY.resolve("deepseek");
  const path = patchFilePath(definition, env);
  await mkdir(env.DSH_HOME, { recursive: true });
  const mine = "- name: '@deepseek-ai/dsh-tool-web'\n  config:\n    enabled: true\n";
  await writeFile(path, mine);
  const calls = [];
  const runner = { available: (command) => command === "dsh", json: () => [], run: (command, args) => calls.push([command, ...args].join(" ")) };
  const marketplace = join(root, "marketplace");
  const installed = await executePluginLifecycle({ action: "install", harnesses: ["dsh"], root: marketplace }, { runner, env });
  assert.deepEqual(calls, ["dsh plugin --profile web add @deepseek-ai/dsh-hooks-claude-code@next"]);
  assert.equal(installed.harnesses[0].installed, true);
  const patched = await readFile(path, "utf8");
  assert.ok(patched.startsWith(mine.trimEnd()));
  assert.match(patched, /- name: "@deepseek-ai\/dsh-hooks-claude-code@next"/);
  assert.ok(patched.includes(JSON.stringify(join(marketplace, "plugins", "habitus-memory-dsh", "hooks", "hooks.json"))));
  // 再装一次：替换受管那段，不重复
  await executePluginLifecycle({ action: "install", harnesses: ["dsh"], root: marketplace }, { runner, env });
  assert.equal((await readFile(path, "utf8")).split("habitus-memory: begin").length, 2);
  await executePluginLifecycle({ action: "remove", harnesses: ["dsh"], root: marketplace }, { runner, env });
  assert.equal(await readFile(path, "utf8"), mine);
  // 流式写法的 patch 不改，报错说怎么手动加
  await writeFile(path, "[{name: x}]\n");
  await assert.rejects(
    executePluginLifecycle({ action: "install", harnesses: ["dsh"], root: marketplace }, { runner, env }),
    /flow-style YAML list/,
  );
  assert.equal(await readFile(path, "utf8"), "[{name: x}]\n");
});

async function mirroredStop(t, events) {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const adapter = createDshAdapter({ readLog: async () => ({ header: header("cut"), events }) });
  return { adapter, config, input: await adapter.prepareInput({ session_id: "cut", transcript_path: "" }, config, "stop") };
}

// dsh 只在 turn/end 之后切（裁定 69），一轮做到一半的事件留到下一批；首批保留会话头 cwd
test("dsh batches end only at turn/end", async (t) => {
  const events = [event(1, "turn/start"), event(2, "user/message"), event(3, "turn/end"), event(4, "turn/start"), event(5, "user/message")];
  const { adapter, config, input } = await mirroredStop(t, events);
  const delta = await adapter.readTranscriptDelta(input, null, config, []);
  assert.equal(delta.records[0].type, "session");
  assert.equal(delta.records[0].cwd, "/w");
  assert.deepEqual(delta.records.slice(1).map((record) => record.seq), [1, 2, 3]);
  const unfinished = await mirroredStop(t, events.slice(3));
  assert.equal(await unfinished.adapter.readTranscriptDelta(unfinished.input, null, unfinished.config, []), null);
});

// 桥把注入的上下文写进会话日志，送回服务前要按回执剥掉
test("blocks the plugin injected are stripped from the dsh log before it is sent", async (t) => {
  const prepared = createContextInjection("用户偏好简洁回答。", "6".repeat(32));
  const events = [event(1, "user/message", { text: `看报错\n${prepared.injection}` }), event(2, "turn/end")];
  const { adapter, config, input } = await mirroredStop(t, events);
  const delta = await adapter.readTranscriptDelta(input, null, config, [prepared.receipt]);
  assert.equal(delta.records.find((record) => record.type === "user/message").data.text, "看报错\n");
  assert.equal(JSON.stringify(delta.records).includes("habitus-memory-context"), false);
});

// 一段里有几轮就给几个轮边界，按轮拼批时才能在每一轮的结束处拆开
test("a dsh delta holding two finished turns reports both turn ends", async (t) => {
  const events = [
    event(1, "turn/start"), event(2, "user/message"), event(3, "turn/end"),
    event(4, "turn/start"), event(5, "user/message"), event(6, "turn/end"),
  ];
  const { adapter, config, input } = await mirroredStop(t, events);
  const delta = await adapter.readTranscriptDelta(input, null, config, []);
  assert.equal(delta.turns[0].records[0].type, "session");
  assert.equal(delta.turns[0].records[0].cwd, "/w");
  assert.deepEqual(
    delta.turns.map((turn) => turn.records.filter((record) => Number.isFinite(record.seq)).map((record) => record.seq)),
    [[1, 2, 3], [4, 5, 6]],
  );
});

// BUG-06：跨进程并发镜像由同一把会话锁串行化，不写出重复 seq 或重复 session 头；后台 worker 与非采集 hook 不重复镜像
test("concurrent dsh mirrors serialize under the session lock without duplicating seqs or headers", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const events = [event(1, "turn/start"), event(2, "user/message"), event(3, "turn/end")];
  const meta = header("race", { cwd: "/work/repo" });
  const results = await Promise.all([
    mirrorEvents(stateRoot, "race", events, meta),
    mirrorEvents(stateRoot, "race", events, meta),
    mirrorEvents(stateRoot, "race", [...events, event(4, "turn/start")], meta),
  ]);
  assert.equal(results.reduce((sum, item) => sum + item.appended, 0), 4);
  const lines = (await readFile(results[0].path, "utf8")).trim().split("\n").map((value) => JSON.parse(value));
  assert.equal(lines.filter((item) => item.type === "session").length, 1);
  assert.equal(lines[0].cwd, "/work/repo");
  assert.deepEqual(lines.slice(1).map((item) => item.seq), [1, 2, 3, 4]);
});

test("dsh worker and non-capture hooks stream only the first header line and never mirror or decompress the full zstd log", { skip: !zlib.zstdCompressSync && "Node without zstd" }, async (t) => {
  const home = await temporaryRoot(t);
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const makeSession = async (id, extraHeader = {}) => {
    const directory = join(home, "sessions", "--w--", encodeSegment(id));
    await mkdir(directory, { recursive: true });
    // 第 1 帧是合法会话头，第 2 帧故意放损坏字节：若误做整份解压必定抛错；流式只读首行应立刻停下并成功返回
    const firstFrame = zlib.zstdCompressSync(Buffer.from(line(header(id, { cwd: "/work/dsh-app", ...extraHeader }))));
    const corruptSecondFrame = Buffer.from("NOT_A_VALID_ZSTD_FRAME_SHOULD_NEVER_BE_DECOMPRESSED");
    const filePath = join(directory, "session.v2.jsonl.zstd");
    await writeFile(filePath, Buffer.concat([firstFrame, corruptSecondFrame]));
    return filePath;
  };
  const mainFile = await makeSession("stream-main");
  await makeSession("stream-child", { parentSession: "stream-main", origin: "subagent" });
  const env = { DSH_HOME: home };
  const adapter = createDshAdapter({ env });

  assert.deepEqual((await readHeaderFromFile(mainFile, true)).cwd, "/work/dsh-app");
  assert.equal((await readSessionHeader("stream-child", env)).parentSession, "stream-main");

  for (const [action, opts] of [["user-prompt", {}], ["session-start", {}], ["stop", { isWorker: true }]]) {
    const main = await adapter.prepareInput({ session_id: "stream-main", transcript_path: "" }, config, action, opts);
    assert.equal(adapter.isSubagent(main), false);
    await assert.rejects(readFile(main.transcript_path, "utf8"), /ENOENT/);
    const child = await adapter.prepareInput({ session_id: "stream-child", transcript_path: "" }, config, action, opts);
    assert.equal(adapter.isSubagent(child), true);
  }
  // 子代理即使在 stop 前台也只读首行，不触碰损坏的第 2 帧
  const subStop = await adapter.prepareInput({ session_id: "stream-child", transcript_path: "" }, config, "stop");
  assert.equal(adapter.isSubagent(subStop), true);
  await assert.rejects(readFile(subStop.transcript_path, "utf8"), /ENOENT/);

  // 自定义 mock：验证 worker / user-prompt / session-start 绝不调全量 readLog
  let fullReads = 0;
  let headerReads = 0;
  const spyAdapter = createDshAdapter({
    readHeader: async () => { headerReads += 1; return header("spy"); },
    readLog: async () => { fullReads += 1; return { header: header("spy"), events: [event(1, "turn/end")] }; },
  });
  await spyAdapter.prepareInput({ session_id: "spy" }, config, "user-prompt");
  await spyAdapter.prepareInput({ session_id: "spy" }, config, "session-start");
  await spyAdapter.prepareInput({ session_id: "spy" }, config, "stop", { isWorker: true });
  assert.equal(headerReads, 3);
  assert.equal(fullReads, 0);
  await spyAdapter.prepareInput({ session_id: "spy" }, config, "stop", { isWorker: false });
  assert.equal(fullReads, 1);
});

// BUG-18：DSH 解码器对完整的中间坏行立刻停在连续可解析边界并报错，绝不跳过坏行把后续高序号事件推进水位；末尾未换行半行照常等待
test("decodeLog fails at a complete corrupt middle line instead of skipping it, while waiting on a trailing partial line", async (t) => {
  const partial = Buffer.from(line(header("s1")) + line(event(1, "turn/start")) + '{"type":"user/mes');
  assert.deepEqual(decodeLog(partial, false).map((item) => item.seq ?? "header"), ["header", 1]);

  const corruptMiddle = Buffer.from(
    line(header("s1", { cwd: "/work/repo" }))
    + line(event(1, "turn/start"))
    + "not valid json\n"
    + line(event(2, "user/message"))
    + line(event(3, "turn/end")),
  );
  let caught;
  assert.throws(() => {
    try { decodeLog(corruptMiddle, false); }
    catch (error) { caught = error; throw error; }
  }, /dsh session log line 3 is invalid JSON/);
  assert.equal(caught.lineNumber, 3);
  assert.deepEqual(caught.validRecords.map((item) => item.seq ?? "header"), ["header", 1]);

  if (zlib.zstdCompressSync) {
    assert.throws(() => decodeLog(zlib.zstdCompressSync(corruptMiddle), true), /dsh session log line 3 is invalid JSON/);
  }

  // 端到端：已镜像到 seq 1 后日志中间出现坏行，Stop 的 prepareInput 报错且绝不把 seq 2/3 推进镜像水位
  const home = await temporaryRoot(t);
  const stateRoot = await temporaryRoot(t);
  const directory = join(home, "sessions", "--w--", encodeSegment("corrupt-s"));
  await mkdir(directory, { recursive: true });
  const logFile = join(directory, "session.jsonl");
  await writeFile(logFile, line(header("corrupt-s", { cwd: "/work/repo" })) + line(event(1, "turn/start")));
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  const adapter = createDshAdapter({ env: { DSH_HOME: home } });
  const first = await adapter.prepareInput({ session_id: "corrupt-s", transcript_path: "" }, config, "stop");
  await writeFile(logFile, corruptMiddle);
  await assert.rejects(adapter.prepareInput({ session_id: "corrupt-s", transcript_path: "" }, config, "stop"), /line 3 is invalid JSON/);
  const lines = (await readFile(first.transcript_path, "utf8")).trim().split("\n").map((value) => JSON.parse(value));
  assert.deepEqual(lines.filter((item) => Number.isFinite(item.seq)).map((item) => item.seq), [1]);
});

// BUG-18：跨多次 Stop 镜像保留一次 header.cwd，不重复写会话头
test("dsh mirror preserves header.cwd once across multiple stops", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const config = { enabled: true, stateRoot, timeoutMs: 1000, maxTranscriptBytes: 1 << 20 };
  let currentEvents = [event(1, "turn/start"), event(2, "user/message"), event(3, "turn/end")];
  const adapter = createDshAdapter({
    readLog: async () => ({ header: header("cwd-s", { cwd: "/work/habitus" }), events: currentEvents }),
  });
  const first = await adapter.prepareInput({ session_id: "cwd-s", transcript_path: "" }, config, "stop");
  const delta1 = await adapter.readTranscriptDelta(first, null, config, []);
  assert.equal(delta1.records[0].type, "session");
  assert.equal(delta1.records[0].cwd, "/work/habitus");

  currentEvents = [...currentEvents, event(4, "turn/start"), event(5, "user/message"), event(6, "turn/end")];
  const second = await adapter.prepareInput({ session_id: "cwd-s", transcript_path: "" }, config, "stop");
  const delta2 = await adapter.readTranscriptDelta(second, delta1.nextCursor, config, []);
  assert.equal(delta2.records.some((record) => record.type === "session"), false);
  assert.deepEqual(delta2.records.map((record) => record.seq), [4, 5, 6]);
});

// 复审回归：>= 5 字节但首帧未写完整的 zstd 半帧与 zstdFrames 口径一致，静默返回 null 等待
test("readHeaderFromFile waits on a truncated first zstd frame of 5 or more bytes", async (t) => {
  if (!zlib.zstdCompressSync) return;
  const dir = await temporaryRoot(t);
  const path = join(dir, "session.jsonl.zstd");
  const full = zlib.zstdCompressSync(Buffer.from(line(header("half-frame", { cwd: "/work/repo" }))));
  const truncated = full.subarray(0, Math.max(8, Math.floor(full.length / 2)));
  assert.ok(truncated.length >= 5 && truncated.length < full.length);
  await writeFile(path, truncated);
  assert.equal(await readHeaderFromFile(path, true), null);
});
