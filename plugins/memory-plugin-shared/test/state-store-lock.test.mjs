import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, rename, rm, stat, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { readState, sessionKey, withSessionLock, writeState } from "../lib/state-store.mjs";

test(
  "a live session lock cannot be stolen solely because its mtime is old",
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-test-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    let active = 0;
    let maximumActive = 0;
    let notifyFirstEntered;
    const firstEntered = new Promise((resolve) => { notifyFirstEntered = resolve; });
    let releaseFirst;
    const firstGate = new Promise((resolve) => { releaseFirst = resolve; });

    const first = withSessionLock(root, "test-host", "session", async () => {
      active += 1;
      maximumActive = Math.max(maximumActive, active);
      notifyFirstEntered();
      await firstGate;
      active -= 1;
    });
    await firstEntered;
    const lock = join(
      root,
      "sessions",
      "test-host",
      `${sessionKey("test-host", "session")}.lock`,
    );
    const stale = new Date(Date.now() - 61_000);
    await utimes(lock, stale, stale);

    let notifySecondEntered;
    const secondEntered = new Promise((resolve) => { notifySecondEntered = resolve; });
    const second = withSessionLock(root, "test-host", "session", async () => {
      active += 1;
      maximumActive = Math.max(maximumActive, active);
      notifySecondEntered();
      active -= 1;
    });
    const enteredBeforeRelease = await Promise.race([
      secondEntered.then(() => true),
      new Promise((resolve) => setTimeout(() => resolve(false), 100)),
    ]);
    releaseFirst();
    await Promise.all([first, second]);

    assert.equal(enteredBeforeRelease, false);
    assert.equal(maximumActive, 1);
  },
);

test("a stale lock is recoverable when its pid was reused by another process", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-reuse-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const directory = join(root, "sessions", "test-host");
  const lock = join(directory, `${sessionKey("test-host", "session")}.lock`);
  await mkdir(lock, { recursive: true });
  const owner = join(lock, "owner.json");
  await writeFile(owner, JSON.stringify({
    schemaVersion: 2,
    ownerToken: "crashed-owner",
    pid: process.pid,
    processIdentity: "different-process-start",
    acquiredAt: new Date(0).toISOString(),
  }));
  const stale = new Date(Date.now() - 301_000);
  await utimes(owner, stale, stale);

  let entered = false;
  await withSessionLock(root, "test-host", "session", async () => { entered = true; });

  assert.equal(entered, true);
});

// 一个肯定不在跑的 pid（kill(pid, 0) 报 ESRCH）
const DEAD_PID = 2 ** 22 + 12345;

// 主人进程已经不在的锁，也要等它旧到一定程度才回收——
// 刚建的锁可能正在写 owner.json，或主人刚崩溃，这时立刻抢会让两个进程同时进锁
test("a fresh lock is not reclaimed even when its owner process is gone", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-fresh-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const lock = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`);
  await mkdir(lock, { recursive: true });
  await writeFile(join(lock, "owner.json"), JSON.stringify({
    schemaVersion: 2, ownerToken: "crashed-owner", pid: DEAD_PID, processIdentity: null, acquiredAt: new Date().toISOString(),
  }));
  let entered = false;
  const waiting = withSessionLock(root, "test-host", "session", async () => { entered = true; });
  await new Promise((resolve) => setTimeout(resolve, 300));
  assert.equal(entered, false);
  await rm(lock, { recursive: true, force: true });
  await waiting;
  assert.equal(entered, true);
});

// 锁在回调期间被别人回收、重新拿走之后，原来那一路放锁时不能把别人的锁删了
test("releasing a lock leaves it alone when someone else owns it by then", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-owner-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const lock = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`);
  await withSessionLock(root, "test-host", "session", async () => {
    await writeFile(join(lock, "owner.json"), JSON.stringify({
      schemaVersion: 2, ownerToken: "next-owner", pid: process.pid, processIdentity: null, acquiredAt: new Date().toISOString(),
    }));
  });
  assert.equal((await stat(join(lock, "owner.json"))).isFile(), true);
});

// 让 withSessionLock 第一次取的时刻（算等锁截止）照常，之后的时刻都往后跳 10 秒：等锁的截止一下就到，不用真等 5 秒
function jumpClockAfterFirstRead(t) {
  const realNow = Date.now;
  let reads = 0;
  Date.now = () => realNow() + (reads++ === 0 ? 0 : 10_000);
  t.after(() => { Date.now = realNow; });
  return () => { Date.now = realNow; };
}

// 主人活着、锁一直被占时，等锁的一方到点（5 秒）报错退出，不陪着挂住宿主的 hook
test("waiting for a session lock that a live owner holds gives up at the deadline", { timeout: 4000 }, async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-deadline-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  let entered;
  const holding = new Promise((resolve) => { entered = resolve; });
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const holder = withSessionLock(root, "test-host", "session", async () => { entered(); await gate; });
  t.after(async () => { release(); await holder; });
  await holding;
  const restore = jumpClockAfterFirstRead(t);
  const contender = withSessionLock(root, "test-host", "session", async () => "entered");
  await assert.rejects(contender, /timed out waiting for the plugin session lock/);
  restore();
});

// 老格式（schemaVersion 1，不记进程身份）的锁，主人进程还活着、
// 锁旧了两分钟（过了 60 秒的一般陈旧线、没过 300 秒）时不回收
test("a lock whose live owner cannot be verified is kept for five minutes, not one", { timeout: 4000 }, async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-unverified-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const lock = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`);
  await mkdir(lock, { recursive: true });
  const owner = join(lock, "owner.json");
  await writeFile(owner, JSON.stringify({ schemaVersion: 1, ownerToken: "old-format-owner", pid: process.pid }));
  const old = new Date(Date.now() - 120_000);
  await utimes(owner, old, old);
  jumpClockAfterFirstRead(t);
  let entered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered = true; }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered, false);
  assert.equal((await stat(owner)).isFile(), true);
});

// 持锁期间刷不了 owner.json 的时刻（锁可能已被当成陈旧收走），回调的结果不算数，报错
test("a callback whose lock heartbeat failed is reported as failed", { timeout: 4000 }, async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-heartbeat-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const realSetInterval = globalThis.setInterval;
  globalThis.setInterval = (callback, _ms, ...rest) => realSetInterval(callback, 5, ...rest);
  t.after(() => { globalThis.setInterval = realSetInterval; });
  const owner = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`, "owner.json");
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {
      await rm(owner);
      await new Promise((resolve) => setTimeout(resolve, 100));
      return "done";
    }),
    /plugin session lock heartbeat failed/,
  );
});

// 格式不对的状态文件读出来就报错，不拿它接着跑
test("a session state with a malformed claimed-reminder list or an empty session id is refused", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-state-test-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const valid = { nativeSessionId: "session", nextSequence: 0, acknowledgedTranscriptCursor: null, injectionReceipts: [] };
  await writeState(root, "test-host", "session", { ...valid, remindersClaimed: [{ request_id: "r1", claimed_at: "2026-10-26T00:00:00Z" }] });
  assert.equal((await readState(root, "test-host", "session")).remindersClaimed.length, 1);
  const cases = [
    [{ ...valid, remindersClaimed: "r1" }, /plugin claimed reminders are invalid/],
    [{ ...valid, remindersClaimed: [{ request_id: "r1" }] }, /plugin claimed reminders are invalid/],
    [{ ...valid, pendingInjectionNonces: "not-an-array" }, /plugin pending injection nonces are invalid/],
    [{ ...valid, pendingInjectionNonces: ["short"] }, /plugin pending injection nonces are invalid/],
    [{ ...valid, nativeSessionId: "" }, /plugin state session is invalid/],
  ];
  for (const [value, error] of cases) {
    await writeState(root, "test-host", "session", value);
    await assert.rejects(readState(root, "test-host", "session"), error);
  }
});

test("windows owner verdict compares the recorded and the live process start times, not the wall clock", async () => {
  const { windowsOwnerVerdict } = await import("../lib/state-store.mjs");
  const recorded = Date.parse("2026-11-07T08:00:00.000Z");
  assert.equal(windowsOwnerVerdict(recorded - 300, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded + 4_000, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded + 60_000, recorded), "reused");
  assert.equal(windowsOwnerVerdict(recorded - 60_000, recorded), "reused");
  assert.equal(windowsOwnerVerdict(null, recorded), null);
  assert.equal(windowsOwnerVerdict(recorded, undefined), null);
});

async function plantOwner(root, processStartedAtMs) {
  const lock = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`);
  await mkdir(lock, { recursive: true });
  const owner = join(lock, "owner.json");
  await writeFile(owner, JSON.stringify({ schemaVersion: 2, ownerToken: "planted", pid: process.pid, processIdentity: null, acquiredAt: new Date().toISOString(), processStartedAtMs }));
  const old = new Date(Date.now() - 600_000);
  await utimes(owner, old, old);
  await utimes(lock, old, old);
}

test(
  "windows: a planted lock whose recorded start differs from the live pid is reclaimed, a matching one is not",
  { skip: process.platform !== "win32" && "Windows 才走进程启动时刻判定" },
  async (t) => {
    const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-win-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"));
    let entered = false;
    await withSessionLock(root, "test-host", "session", async () => { entered = true; });
    assert.equal(entered, true);

    await plantOwner(root, Math.round(performance.timeOrigin));
    await assert.rejects(
      withSessionLock(root, "test-host", "session", async () => {}),
      /timed out waiting for the plugin session lock/,
    );
  },
);

// 改名到含 marker 的目标时，前 failures 次按 code 失败，之后照真改名；calls() 是改到这类目标的次数
function flakyRename(marker, code, failures) {
  let calls = 0;
  const flaky = async (from, to) => {
    if (to.includes(marker)) {
      calls += 1;
      if (calls <= failures) throw Object.assign(new Error(`${code}: simulated rename failure`), { code });
    }
    return rename(from, to);
  };
  return { rename: flaky, calls: () => calls };
}

function lockPath(root) {
  return join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`);
}

test("on Windows a lock that briefly cannot be renamed away is still released and the callback result is kept", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-release-retry-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const flaky = flakyRename(".released-", "EPERM", 2);
  const result = await withSessionLock(root, "test-host", "session", async () => "done", { rename: flaky.rename, platform: "win32" });
  assert.equal(result, "done");
  assert.equal(flaky.calls(), 3);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });
});

test("on Windows releasing gives up after its bounded retries and reports the error, keeping the lock", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-release-exhausted-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const flaky = flakyRename(".released-", "EBUSY", Infinity);
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "done", { rename: flaky.rename, platform: "win32" }),
    { code: "EBUSY" },
  );
  assert.equal(flaky.calls(), 6);
  assert.equal((await stat(join(lockPath(root), "owner.json"))).isFile(), true);
});

test("off Windows a release that cannot rename is reported at once, without retrying", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-release-posix-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const flaky = flakyRename(".released-", "EPERM", 1);
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "done", { rename: flaky.rename, platform: "linux" }),
    { code: "EPERM" },
  );
  assert.equal(flaky.calls(), 1);
});

test("on Windows a stale lock that briefly cannot be renamed away is reclaimed on a later try", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-reclaim-retry-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(lockPath(root), { recursive: true });
  const owner = join(lockPath(root), "owner.json");
  await writeFile(owner, JSON.stringify({
    schemaVersion: 2, ownerToken: "crashed-owner", pid: DEAD_PID, processIdentity: null, acquiredAt: new Date(0).toISOString(),
  }));
  const stale = new Date(Date.now() - 61_000);
  await utimes(owner, stale, stale);
  const flaky = flakyRename(".stale-", "EACCES", 1);
  let entered = false;
  await withSessionLock(root, "test-host", "session", async () => { entered = true; }, { rename: flaky.rename, platform: "win32" });
  assert.equal(entered, true);
  assert.equal(flaky.calls(), 2);
});

// 删含 marker 的隔离目录时一律按 code 失败，记下每次传的选项
function failingRm(marker, code) {
  const options = [];
  const failing = async (path, value) => {
    if (path.includes(marker)) {
      options.push(value);
      throw Object.assign(new Error(`${code}: simulated rm failure`), { code });
    }
    return rm(path, value);
  };
  return { rm: failing, options: () => options };
}

test("a released lock whose quarantine cannot be deleted still returns the callback result", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-release-rm-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const failing = failingRm(".released-", "EPERM");
  const result = await withSessionLock(root, "test-host", "session", async () => "done", { rm: failing.rm, platform: "win32" });
  assert.equal(result, "done");
  assert.equal(failing.options().length, 1);
  assert.ok(failing.options()[0].maxRetries > 0);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });
  let entered = false;
  await withSessionLock(root, "test-host", "session", async () => { entered = true; });
  assert.equal(entered, true);
});

test("a stale lock is still reclaimed when its quarantine cannot be deleted", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-reclaim-rm-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(lockPath(root), { recursive: true });
  const owner = join(lockPath(root), "owner.json");
  await writeFile(owner, JSON.stringify({
    schemaVersion: 2, ownerToken: "crashed-owner", pid: DEAD_PID, processIdentity: null, acquiredAt: new Date(0).toISOString(),
  }));
  const stale = new Date(Date.now() - 61_000);
  await utimes(owner, stale, stale);
  const failing = failingRm(".stale-", "EBUSY");
  let entered = false;
  await withSessionLock(root, "test-host", "session", async () => { entered = true; }, { rm: failing.rm, platform: "win32" });
  assert.equal(entered, true);
  assert.equal(failing.options().length, 1);
});

// 心跳新鲜的锁，等锁的一方只看修改时间、不打开 owner.json（Windows 上开着它会挡住持锁者改名放锁）
test("a contender does not open owner.json while the lock's heartbeat is fresh", { timeout: 4000 }, async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-fresh-read-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  let entered;
  const holding = new Promise((resolve) => { entered = resolve; });
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const holder = withSessionLock(root, "test-host", "session", async () => { entered(); await gate; });
  t.after(async () => { release(); await holder; });
  await holding;
  let ownerReads = 0;
  const countingReadFile = async (path, ...rest) => {
    if (String(path).endsWith("owner.json")) ownerReads += 1;
    return readFile(path, ...rest);
  };
  const restore = jumpClockAfterFirstRead(t);
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "entered", { readFile: countingReadFile }),
    /timed out waiting for the plugin session lock/,
  );
  restore();
  assert.equal(ownerReads, 0);
});
