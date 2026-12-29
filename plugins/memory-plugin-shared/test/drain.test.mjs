import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { claimOutboxItem, listOutbox } from "../lib/outbox.mjs";
import { PluginCore } from "../lib/plugin-core.mjs";
import { readState, writeState } from "../lib/state-store.mjs";

const FEATURES = ["conversation_cursor", "flush", "recall", "remember", "remember_idempotency_v1"];
const HOST = "test-host";

function cursorAt(byteOffset) {
  return { schemaVersion: 2, generation: 0, fileIdentity: "test:0", byteOffset, lineCount: byteOffset, prefixDigest: "0".repeat(64) };
}

function adapter() {
  return {
    host: HOST,
    protocol: "codex_rollout",
    nativeSessionId: (input) => input.session_id,
    conversationId: (input) => `test-${input.session_id}`,
    prompt: (input) => input.prompt || "",
    successOutput: () => ({}),
    contextOutput: (context) => ({ context }),
    readTranscriptDelta: async (_input, cursor) => {
      const offset = cursor?.byteOffset || 0;
      return { records: [{ offset }], startCursor: cursor, nextCursor: cursorAt(offset + 1), afterTurn: true };
    },
  };
}

function service(overrides = {}) {
  const calls = { cursor: 0, remember: [], flush: 0, recall: 0 };
  const remote = {
    calls,
    sequence: 0,
    capabilities: async () => ({ ok: true, result: { api_version: "1.0", protocols: ["codex_rollout"], features: FEATURES } }),
    cursor: async () => { calls.cursor += 1; return { ok: true, result: { next_sequence: remote.sequence } }; },
    remember: async (item) => remote.accept(item),
    accept: (item) => {
      calls.remember.push(item.deliveryId);
      remote.sequence = item.startSequence + 1;
      return { ok: true, result: { next_sequence: remote.sequence } };
    },
    flush: async () => { calls.flush += 1; return { ok: true, result: {} }; },
    ready: async () => ({ ok: true, result: { ready: true, recall_ready: true } }),
    recall: async () => { calls.recall += 1; return { ok: true, result: { context: "remembered" } }; },
    ...overrides,
  };
  return remote;
}

async function temporaryRoot(t) {
  const root = await mkdtemp(join(tmpdir(), "habitus-drain-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  return root;
}

function gate() {
  let open;
  const opened = new Promise((resolve) => { open = resolve; });
  return { opened, open };
}

function openedBefore(door, operation, what) {
  return Promise.race([
    door.opened,
    operation.then((result) => { throw new Error(`${what} finished without opening the gate: ${JSON.stringify(result)}`); }),
  ]);
}

test("two concurrent drains of one session deliver each batch exactly once", { timeout: 20_000 }, async (t) => {
  const stateRoot = await temporaryRoot(t);
  const input = { session_id: "concurrent" };
  const started = gate();
  const release = gate();
  const sending = [];
  const remote = service({
    remember: async (item) => {
      sending.push(item.deliveryId);
      started.open();
      await release.opened;
      return remote.accept(item);
    },
  });
  const stopWorker = new PluginCore({ stateRoot, timeoutMs: 1000 }, { service: remote });
  const startWorker = new PluginCore({ stateRoot, timeoutMs: 1000 }, { service: remote });
  await stopWorker.enqueueCapture(adapter(), input);
  await stopWorker.enqueueCapture(adapter(), input);

  const first = stopWorker.drain(adapter(), input);
  try {
    await openedBefore(started, first, "the first drain");
    const inflight = (await listOutbox(stateRoot, HOST, input.session_id))[0];
    assert.equal(inflight.status, "inflight");
    assert.ok(Date.parse(inflight.claimExpiresAt) - Date.now() >= 25_000, `lease ends at ${inflight.claimExpiresAt}`);
    const second = await Promise.race([
      startWorker.recoverPending(adapter(), input),
      new Promise((resolve) => setTimeout(() => resolve("second drain is sending too"), 2_000)),
    ]);
    assert.deepEqual(sending, [inflight.id]);
    assert.equal(second.current.pending, inflight.id);
    assert.equal(second.current.retryable, true);
  } finally {
    release.open();
  }
  assert.equal((await first).drained, 2);
  assert.equal(new Set(sending).size, 2);
  assert.deepEqual(remote.calls.remember, sending);
  assert.deepEqual(await listOutbox(stateRoot, HOST, input.session_id), []);
  assert.equal((await readState(stateRoot, HOST, input.session_id)).nextSequence, 2);
});

test("a remember answer for a claim that was taken over in the meantime is not acknowledged", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const input = { session_id: "superseded" };
  const core = new PluginCore({ stateRoot, timeoutMs: 1000 }, {
    service: service({
      remember: async (item) => {
        await claimOutboxItem(stateRoot, (await listOutbox(stateRoot, HOST, input.session_id))[0], "other-worker", 60_000);
        return { ok: true, result: { next_sequence: item.startSequence + 1 } };
      },
    }),
  });
  await core.enqueueCapture(adapter(), input);
  const result = await core.drain(adapter(), input);
  assert.equal(result.retryable, true);
  const [item] = await listOutbox(stateRoot, HOST, input.session_id);
  assert.equal(item.status, "inflight");
  assert.equal(item.claimToken, "other-worker");
  assert.equal((await readState(stateRoot, HOST, input.session_id)).nextSequence, 0);
});

test("a service cursor behind the acknowledged plugin state blocks the batch instead of renumbering it", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const input = { session_id: "cursor-behind" };
  const remote = service({ cursor: async () => ({ ok: true, result: { next_sequence: 3 } }) });
  const core = new PluginCore({ stateRoot, timeoutMs: 1000 }, { service: remote });
  await core.enqueueCapture(adapter(), input);
  await writeState(stateRoot, HOST, input.session_id, { ...await readState(stateRoot, HOST, input.session_id), nextSequence: 5 });
  const result = await core.drain(adapter(), input);
  const [item] = await listOutbox(stateRoot, HOST, input.session_id);
  assert.equal(result.blocked, item.id);
  assert.equal(item.status, "blocked");
  assert.equal(item.blockedReason, "service cursor moved behind acknowledged plugin state");
  assert.equal(remote.calls.remember.length, 0);
});

test("binding a batch records the service cursor in the session state", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const input = { session_id: "bind-cursor" };
  const core = new PluginCore({ stateRoot, timeoutMs: 1000 }, {
    service: service({
      cursor: async () => ({ ok: true, result: { next_sequence: 7 } }),
      remember: async () => ({ ok: false, retryable: true, error: "connection lost" }),
    }),
  });
  await core.enqueueCapture(adapter(), input);
  await core.drain(adapter(), input);
  const [item] = await listOutbox(stateRoot, HOST, input.session_id);
  assert.equal(item.status, "bound");
  assert.equal(item.startSequence, 7);
  assert.equal((await readState(stateRoot, HOST, input.session_id)).nextSequence, 7);
});

test("an acknowledgement that does not move the sequence forward blocks the batch", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const input = { session_id: "flat-ack" };
  const core = new PluginCore({ stateRoot, timeoutMs: 1000 }, {
    service: service({ remember: async (item) => ({ ok: true, result: { next_sequence: item.startSequence } }) }),
  });
  await core.enqueueCapture(adapter(), input);
  const result = await core.drain(adapter(), input);
  const [item] = await listOutbox(stateRoot, HOST, input.session_id);
  assert.equal(result.blocked, item.id);
  assert.equal(item.blockedReason, "service returned an invalid remember acknowledgement");
  const state = await readState(stateRoot, HOST, input.session_id);
  assert.equal(state.nextSequence, 0);
  assert.equal(state.acknowledgedTranscriptCursor, null);
});

test("flush does not ask the service to seal the segment while batches are still queued", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const input = { session_id: "flush-pending" };
  const remote = service({ remember: async () => ({ ok: false, retryable: true, error: "connection lost" }) });
  const core = new PluginCore({ stateRoot, timeoutMs: 1000 }, { service: remote });
  await core.enqueueCapture(adapter(), input);
  const flushed = await core.flush(adapter(), input);
  assert.equal(flushed.ok, false);
  assert.equal(flushed.reason, "outbox_not_empty");
  assert.equal(remote.calls.flush, 0);
});

test("recall stays silent while the service reports it is not ready", async (t) => {
  const stateRoot = await temporaryRoot(t);
  const remote = service({ ready: async () => ({ ok: true, result: { ready: false, recall_ready: false, status: "unhealthy" } }) });
  const core = new PluginCore({ stateRoot, timeoutMs: 1000 }, { service: remote });
  assert.equal(await core.recall(adapter(), { session_id: "not-ready", prompt: "你好" }), "");
  assert.equal(remote.calls.recall, 0);
});
