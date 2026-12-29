import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { createRequire, syncBuiltinESMExports } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { outboxInventory } from "../doctor.mjs";

import {
  acknowledgeOutboxItem,
  bindOutboxItem,
  blockOutboxItem,
  claimIsActive,
  claimOutboxItem,
  enqueueDelta,
  inventoryOutbox,
  listOutbox,
  listPendingSessions,
  releaseOutboxItem,
} from "../lib/outbox.mjs";
import { sessionKey } from "../lib/state-store.mjs";

function draft(start, end) {
  return {
    host: "test-host",
    nativeSessionId: "session-1",
    conversationId: "conv-1",
    startedOn: "2026-10-19",
    protocol: "normalized",
    payload: { messages: [] },
    occurredAt: "2026-10-19T00:00:00.000Z",
    afterTurn: true,
    transcriptStartCursor: { generation: 1, byteOffset: start },
    transcriptEndCursor: { generation: 1, byteOffset: end },
  };
}

async function acknowledge(root, item) {
  const bound = await bindOutboxItem(root, item, 0);
  const claimed = await claimOutboxItem(root, bound, "claim", 60_000);
  await acknowledgeOutboxItem(root, claimed, "claim");
}

test("acknowledging the last item of a session removes its empty outbox directory", async () => {
  const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
  const first = await enqueueDelta(root, draft(0, 10));
  const second = await enqueueDelta(root, draft(10, 20));
  assert.deepEqual(await listPendingSessions(root, "test-host"), ["session-1"]);
  await acknowledge(root, first);
  assert.equal((await readdir(join(root, "outbox", "test-host"))).length, 1);
  await acknowledge(root, second);
  assert.deepEqual(await readdir(join(root, "outbox", "test-host")), []);
  assert.deepEqual(await listPendingSessions(root, "test-host"), []);
  assert.deepEqual(await listOutbox(root, "test-host", "session-1"), []);
  const again = await enqueueDelta(root, draft(20, 30));
  assert.equal((await listOutbox(root, "test-host", "session-1"))[0].id, again.id);
});

test("the doctor's outbox inventory skips a session directory or an item that an acknowledgement removed mid-listing", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const hostRoot = join(root, "outbox", "test-host");
  await enqueueDelta(root, { ...draft(0, 10), createdAt: new Date().toISOString() });
  const vanishedItem = join(hostRoot, sessionKey("test-host", "session-2"));
  await mkdir(vanishedItem, { recursive: true });
  await symlink(join(root, "acknowledged.json"), join(vanishedItem, "0-0.json"));
  const vanishedSession = join(hostRoot, sessionKey("test-host", "session-3"));
  await mkdir(vanishedSession, { recursive: true });
  const fsPromises = createRequire(import.meta.url)("node:fs/promises");
  const readdirOriginal = fsPromises.readdir;
  fsPromises.readdir = async (path, ...rest) => {
    const entries = await readdirOriginal(path, ...rest);
    if (path === hostRoot) await rm(vanishedSession, { recursive: true, force: true });
    return entries;
  };
  syncBuiltinESMExports();
  try {
    const inventory = await outboxInventory(root);
    assert.equal(inventory.queued, 1);
    assert.equal(inventory.missingState, 1);
  } finally {
    fsPromises.readdir = readdirOriginal;
    syncBuiltinESMExports();
  }
});

function cursorDraft(startGeneration, start, endGeneration, end) {
  return {
    ...draft(start, end),
    transcriptStartCursor: { generation: startGeneration, byteOffset: start },
    transcriptEndCursor: { generation: endGeneration, byteOffset: end },
  };
}

test("the outbox lists deliveries in transcript order whatever the digit count or generation", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const later = await enqueueDelta(root, cursorDraft(2, 0, 2, 5));
  const tenth = await enqueueDelta(root, cursorDraft(1, 10, 1, 100));
  const first = await enqueueDelta(root, cursorDraft(1, 0, 1, 9));
  const ninth = await enqueueDelta(root, cursorDraft(1, 9, 1, 10));
  assert.deepEqual((await listOutbox(root, "test-host", "session-1")).map((item) => item.id), [first.id, ninth.id, tenth.id, later.id]);
});

test("a claim is active only while its lease has not expired", () => {
  const now = Date.parse("2026-10-23T00:00:00Z");
  const inflight = { status: "inflight", claimToken: "a", claimExpiresAt: "2026-10-23T00:00:30Z" };
  assert.equal(claimIsActive(inflight, now), true);
  assert.equal(claimIsActive({ ...inflight, claimExpiresAt: "2026-10-22T23:59:30Z" }, now), false);
  assert.equal(claimIsActive({ ...inflight, status: "bound" }, now), false);
  assert.equal(claimIsActive({ ...inflight, claimExpiresAt: null }, now), false);
});

test("release, block and acknowledge refuse a claim token that no longer holds the item", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const bound = await bindOutboxItem(root, await enqueueDelta(root, draft(0, 10)), 0);
  const stale = await claimOutboxItem(root, bound, "first", 60_000);
  const current = await claimOutboxItem(root, stale, "second", 60_000);
  const path = join(root, "outbox", "test-host", sessionKey("test-host", "session-1"), current.filename);
  const before = await readFile(path, "utf8");
  await assert.rejects(releaseOutboxItem(root, current, "first"), /outbox release lost its claim/);
  await assert.rejects(blockOutboxItem(root, current, "rejected", "first"), /outbox claim was superseded/);
  await assert.rejects(acknowledgeOutboxItem(root, current, "first"), /outbox acknowledgement lost its claim/);
  assert.equal(await readFile(path, "utf8"), before);
  assert.equal(JSON.parse(before).claimToken, "second");
});

test("the outbox inventory refuses an item filed under another session or with an invalid schema", async (t) => {
  const cases = [
    [(item) => ({ ...item, nativeSessionId: "session-2" }), /outbox session key is invalid/],
    [(item) => ({ ...item, schemaVersion: 99 }), /outbox item schema is invalid/],
    [(item) => ({ ...item, deliveryId: "not-hex" }), /outbox item schema is invalid/],
  ];
  for (const [change, error] of cases) {
    const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const item = await enqueueDelta(root, draft(0, 10));
    const path = join(root, "outbox", "test-host", sessionKey("test-host", "session-1"), item.filename);
    const { filename: _filename, ...stored } = item;
    await writeFile(path, JSON.stringify(change(stored)));
    await assert.rejects(inventoryOutbox(root), error);
  }
});

test("listing a session's deliveries or the sessions with pending deliveries refuses an item with an invalid schema", async (t) => {
  const cases = [
    [(item) => ({ ...item, schemaVersion: 1 }), /invalid plugin outbox item/, /invalid plugin outbox session/],
    [(item) => ({ ...item, deliveryId: "not-hex" }), /invalid plugin outbox item/, null],
    [(item) => ({ ...item, nativeSessionId: 7 }), null, /invalid plugin outbox session/],
  ];
  for (const [change, itemError, sessionError] of cases) {
    const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    const item = await enqueueDelta(root, draft(0, 10));
    const path = join(root, "outbox", "test-host", sessionKey("test-host", "session-1"), item.filename);
    const { filename: _filename, ...stored } = item;
    await writeFile(path, JSON.stringify(change(stored)));
    if (itemError) await assert.rejects(listOutbox(root, "test-host", "session-1"), itemError);
    if (sessionError) await assert.rejects(listPendingSessions(root, "test-host"), sessionError);
  }
});

test("only a bound or inflight delivery can be claimed", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-outbox-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const queued = await enqueueDelta(root, draft(0, 10));
  await assert.rejects(claimOutboxItem(root, queued, "claim", 60_000), /only a bound item can be claimed/);
  const blocked = await blockOutboxItem(root, await bindOutboxItem(root, queued, 0), "rejected");
  await assert.rejects(claimOutboxItem(root, blocked, "claim", 60_000), /only a bound item can be claimed/);
  assert.equal((await listOutbox(root, "test-host", "session-1"))[0].status, "blocked");
  const reclaimed = await claimOutboxItem(root, await bindOutboxItem(root, blocked, 0), "claim", 60_000);
  assert.equal((await claimOutboxItem(root, reclaimed, "again", 60_000)).claimToken, "again");
});
