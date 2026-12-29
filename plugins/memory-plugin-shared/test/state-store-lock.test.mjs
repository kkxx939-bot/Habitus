import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, readFile, rename, rm, stat, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PassThrough } from "node:stream";
import test from "node:test";

import {
  WINDOWS_PROCESS_START_TIMEOUT_MS,
  readState,
  readWindowsProcessStart,
  sessionKey,
  windowsOwnerVerdict,
  withSessionLock,
  writeState,
} from "../lib/state-store.mjs";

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

const DEAD_PID = 2 ** 22 + 12345;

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

function jumpClockAfterFirstRead(t) {
  const realNow = Date.now;
  let reads = 0;
  Date.now = () => realNow() + (reads++ === 0 ? 0 : 10_000);
  t.after(() => { Date.now = realNow; });
  return () => { Date.now = realNow; };
}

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

test("windows owner verdict compares the recorded and the live process start times asymmetrically", async () => {
  const recorded = Date.parse("2026-11-07T08:00:00.000Z");
  assert.equal(windowsOwnerVerdict(recorded - 300, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded - 15_000, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded - 30_000, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded - 30_001, recorded), "reused");
  assert.equal(windowsOwnerVerdict(recorded + 4_000, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded + 5_000, recorded), "holder");
  assert.equal(windowsOwnerVerdict(recorded + 5_001, recorded), "reused");
  assert.equal(windowsOwnerVerdict(recorded + 15_000, recorded), "reused");
  assert.equal(windowsOwnerVerdict(recorded + 60_000, recorded), "reused");
  assert.equal(windowsOwnerVerdict(recorded - 60_000, recorded), "reused");
  assert.equal(windowsOwnerVerdict(null, recorded), null);
  assert.equal(windowsOwnerVerdict(recorded, undefined), null);
});

async function plantOwner(root, processStartedAtMs, staleAgeMs = 600_000, extra = {}) {
  const lock = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`);
  await mkdir(lock, { recursive: true });
  const owner = join(lock, "owner.json");
  await writeFile(owner, JSON.stringify({
    schemaVersion: 2,
    ownerToken: "planted",
    pid: process.pid,
    processIdentity: null,
    acquiredAt: new Date().toISOString(),
    processStartedAtMs,
    ...extra,
  }));
  const old = new Date(Date.now() - staleAgeMs);
  await utimes(owner, old, old);
  await utimes(lock, old, old);
}

test(
  "windows: a planted lock whose recorded start differs from the live pid is reclaimed, a matching one is not",
  { skip: process.platform !== "win32" && "Windows 才走进程启动时刻判定", timeout: 90_000 },
  async (t) => {
    const recordedNow = Math.round(performance.timeOrigin);
    let directFailure = null;
    const liveStart = await readWindowsProcessStart(process.pid, {
      onFailure: (detail) => { directFailure = detail; },
    });
    assert.ok(
      Number.isFinite(liveStart),
      `readWindowsProcessStart(${process.pid}) returned ${liveStart} (${JSON.stringify(directFailure)})`,
    );
    assert.equal(
      windowsOwnerVerdict(liveStart, recordedNow),
      "holder",
      `liveStart=${liveStart} recordedNow=${recordedNow} delta=${liveStart - recordedNow}ms`,
    );

    const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-win-"));
    t.after(() => rm(root, { recursive: true, force: true }));
    await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 120_000);
    let entered = false;
    let part1Queries = 0;
    let part1Start = null;
    let part1Failure = null;
    try {
      await withSessionLock(root, "test-host", "session", async () => { entered = true; }, {
        waitMs: 25_000,
        readWindowsProcessStart: async (pid, options) => {
          part1Queries += 1;
          part1Start = await readWindowsProcessStart(pid, {
            ...options,
            onFailure: (detail) => {
              part1Failure = detail;
              options?.onFailure?.(detail);
            },
          });
          return part1Start;
        },
      });
    } catch (error) {
      assert.fail(`Part 1 reclaim failed: ${error?.message || error} (queries=${part1Queries} start=${part1Start} failure=${JSON.stringify(part1Failure)})`);
    }
    assert.equal(entered, true);
    assert.equal(part1Queries, 1);
    assert.ok(Number.isFinite(part1Start));

    await plantOwner(root, recordedNow, 600_000);
    const lockOwnerPath = join(root, "sessions", "test-host", `${sessionKey("test-host", "session")}.lock`, "owner.json");
    let queries = 0;
    let observedStart = null;
    let observedFailure = null;
    let clockOffset = 0;
    let part2Entered = false;
    await assert.rejects(
      withSessionLock(root, "test-host", "session", async () => { part2Entered = true; }, {
        waitMs: 25_000,
        now: () => Date.now() + clockOffset,
        sleep: async () => { clockOffset += 30_000; },
        readWindowsProcessStart: async (pid, options) => {
          queries += 1;
          observedStart = await readWindowsProcessStart(pid, {
            ...options,
            onFailure: (detail) => {
              observedFailure = detail;
              options?.onFailure?.(detail);
            },
          });
          return observedStart;
        },
      }),
      /timed out waiting for the plugin session lock/,
    );
    assert.equal(part2Entered, false);
    assert.equal(queries, 1, `expected 1 real Windows query, failure=${JSON.stringify(observedFailure)}`);
    assert.ok(
      Number.isFinite(observedStart),
      `Part 2 readWindowsProcessStart(${process.pid}) returned ${observedStart} (${JSON.stringify(observedFailure)})`,
    );
    assert.equal(windowsOwnerVerdict(observedStart, recordedNow), "holder");
    assert.equal(JSON.parse(await readFile(lockOwnerPath, "utf8")).ownerToken, "planted");
  },
);

function createFakeChild({ onKill } = {}) {
  const child = new EventEmitter();
  child.stdout = new PassThrough();
  child.killed = false;
  child.unrefCalled = false;
  child.killCalls = 0;
  child.kill = () => {
    child.killCalls += 1;
    child.killed = true;
    onKill?.(child);
    return true;
  };
  child.unref = () => { child.unrefCalled = true; };
  return child;
}

test("readWindowsProcessStart spawns powershell with ignored stdin/stderr, strict UTC parsing, and bounded lifecycle", async () => {
  assert.equal(WINDOWS_PROCESS_START_TIMEOUT_MS, 20_000);

  let unexpectedSpawns = 0;
  const neverSpawn = () => { unexpectedSpawns += 1; return createFakeChild(); };
  assert.equal(await readWindowsProcessStart(123, { platform: "linux", spawn: neverSpawn }), null);
  for (const badPid of [0, -1, 1.5, NaN, "123", 2_147_483_648]) {
    assert.equal(await readWindowsProcessStart(badPid, { platform: "win32", spawn: neverSpawn }), null);
  }
  let budgetFailure = null;
  assert.equal(
    await readWindowsProcessStart(123, { platform: "win32", timeoutMs: 0, spawn: neverSpawn, onFailure: (d) => { budgetFailure = d; } }),
    null,
  );
  assert.equal(budgetFailure?.reason, "budget_exhausted");
  assert.equal(unexpectedSpawns, 0);

  let captured = null;
  const iso = "2026-12-29T03:50:56.1234567Z";
  const parsed = await readWindowsProcessStart(2016, {
    platform: "win32",
    env: { SYSTEMROOT: "D:\\CustomWin" },
    spawn: (executable, args, options) => {
      captured = { executable, args, options };
      const child = createFakeChild();
      queueMicrotask(() => {
        child.stdout.write("\uFEFF2026-12-29T03:50:");
        child.stdout.end("56.1234567Z\r\n");
        child.emit("close", 0, null);
      });
      return child;
    },
  });
  assert.equal(parsed, Date.parse("2026-12-29T03:50:56.123Z"));
  assert.equal(captured.executable, "D:\\CustomWin\\System32\\WindowsPowerShell\\v1.0\\powershell.exe");
  assert.deepEqual(captured.args.slice(0, 4), ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command"]);
  assert.match(captured.args[4], /GetProcessById\(2016\)\.StartTime\.ToUniversalTime\(\)\.ToString\('o', \[Globalization\.CultureInfo\]::InvariantCulture\)/);
  assert.equal(captured.options.shell, false);
  assert.deepEqual(captured.options.stdio, ["ignore", "pipe", "ignore"]);
  assert.equal(captured.options.windowsHide, true);

  let whitespaceExe = null;
  await readWindowsProcessStart(2016, {
    platform: "win32",
    env: { SystemRoot: "   ", windir: "E:\\WinDir" },
    spawn: (executable) => {
      whitespaceExe = executable;
      const child = createFakeChild();
      queueMicrotask(() => { child.stdout.end(`${iso}\r\n`); child.emit("close", 0, null); });
      return child;
    },
  });
  assert.equal(whitespaceExe, "E:\\WinDir\\System32\\WindowsPowerShell\\v1.0\\powershell.exe");

  for (const badEnv of [
    { SystemRoot: "Windows", windir: "relative\\win" },
    { SystemRoot: "\\Windows", windir: "/Windows" },
    { SystemRoot: "\\\\server\\share" },
  ]) {
    let resolvedExe = null;
    await readWindowsProcessStart(2016, {
      platform: "win32",
      env: badEnv,
      spawn: (executable) => {
        resolvedExe = executable;
        const child = createFakeChild();
        queueMicrotask(() => { child.stdout.end(`${iso}\r\n`); child.emit("close", 0, null); });
        return child;
      },
    });
    assert.equal(resolvedExe, "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe", `failed for ${JSON.stringify(badEnv)}`);
  }

  for (const badOut of [
    "",
    "0\r\n",
    "2026\r\n",
    "2026-02-30T12:00:00.1234567Z\r\n",
    "2026-13-01T00:00:00.0000000Z\r\n",
    "2026-12-29T03:50:56.1234567+08:00\r\n",
    `${iso}\r\n${iso}\r\n`,
    `WARNING: noise\r\n${iso}\r\n`,
  ]) {
    let failure = null;
    const value = await readWindowsProcessStart(2016, {
      platform: "win32",
      onFailure: (d) => { failure = d; },
      spawn: () => {
        const child = createFakeChild();
        queueMicrotask(() => {
          child.stdout.end(badOut);
          child.emit("close", 0, null);
        });
        return child;
      },
    });
    assert.equal(value, null, `should reject ${JSON.stringify(badOut)}`);
    assert.equal(failure?.reason, "invalid_output");
  }

  let nonzeroFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      onFailure: (d) => { nonzeroFailure = d; },
      spawn: () => {
        const child = createFakeChild();
        queueMicrotask(() => {
          child.stdout.end(`${iso}\r\n`);
          child.emit("close", 1, null);
        });
        return child;
      },
    }),
    null,
  );
  assert.equal(nonzeroFailure?.reason, "nonzero_exit");

  let syncFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      onFailure: (d) => { syncFailure = d; },
      spawn: () => { throw new Error("EMFILE"); },
    }),
    null,
  );
  assert.equal(syncFailure?.reason, "spawn_error");

  let asyncFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      onFailure: (d) => { asyncFailure = d; },
      spawn: () => {
        const child = createFakeChild();
        queueMicrotask(() => {
          child.emit("error", Object.assign(new Error("ENOENT"), { code: "ENOENT" }));
          child.emit("close", null, null);
        });
        return child;
      },
    }),
    null,
  );
  assert.equal(asyncFailure?.reason, "spawn_error");

  let missingStdoutChild = null;
  let missingStdoutFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      onFailure: (d) => { missingStdoutFailure = d; },
      spawn: () => {
        missingStdoutChild = new EventEmitter();
        missingStdoutChild.stdout = null;
        missingStdoutChild.unrefCalled = false;
        missingStdoutChild.kill = () => true;
        missingStdoutChild.unref = () => { missingStdoutChild.unrefCalled = true; };
        return missingStdoutChild;
      },
    }),
    null,
  );
  assert.equal(missingStdoutFailure?.reason, "spawn_error");
  assert.equal(missingStdoutChild.unrefCalled, true);
  missingStdoutChild.emit("error", Object.assign(new Error("EMFILE"), { code: "EMFILE" }));

  const exactIso = `${iso}\r\n`;
  const exactBytes = Buffer.byteLength(exactIso);
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      maxOutputBytes: exactBytes,
      spawn: () => {
        const child = createFakeChild();
        queueMicrotask(() => { child.stdout.end(exactIso); child.emit("close", 0, null); });
        return child;
      },
    }),
    Date.parse("2026-12-29T03:50:56.123Z"),
  );

  let overflowChild = null;
  let overflowFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      maxOutputBytes: exactBytes - 1,
      onFailure: (d) => { overflowFailure = d; },
      spawn: () => {
        overflowChild = createFakeChild({ onKill: (c) => queueMicrotask(() => c.emit("close", null, "SIGTERM")) });
        queueMicrotask(() => { overflowChild.stdout.write(exactIso); });
        return overflowChild;
      },
    }),
    null,
  );
  assert.equal(overflowFailure?.reason, "overflow");
  assert.equal(overflowChild.killCalls, 1);
  assert.equal(overflowChild.stdout.destroyed, true);

  let stdoutErrFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      onFailure: (d) => { stdoutErrFailure = d; },
      spawn: () => {
        const child = createFakeChild({ onKill: (c) => queueMicrotask(() => c.emit("close", 0, null)) });
        queueMicrotask(() => {
          child.stdout.write(exactIso);
          child.stdout.emit("error", new Error("EIO"));
        });
        return child;
      },
    }),
    null,
  );
  assert.equal(stdoutErrFailure?.reason, "stdout_error");

  for (const mode of ["sync", "async"]) {
    let killErrChild = null;
    let killErrFailure = null;
    assert.equal(
      await readWindowsProcessStart(2016, {
        platform: "win32",
        timeoutMs: 20,
        onFailure: (d) => { killErrFailure = d; },
        spawn: () => {
          killErrChild = createFakeChild({
            onKill: (c) => {
              const emitErr = () => c.emit("error", Object.assign(new Error("EPERM"), { code: "EPERM" }));
              if (mode === "sync") emitErr();
              else queueMicrotask(emitErr);
            },
          });
          return killErrChild;
        },
      }),
      null,
    );
    assert.equal(killErrFailure?.reason, "timeout", `mode=${mode} must keep timeout reason`);
    assert.equal(killErrChild.unrefCalled, true, `mode=${mode} must unref surviving child`);
  }

  let hungChild = null;
  let timeoutFailure = null;
  assert.equal(
    await readWindowsProcessStart(2016, {
      platform: "win32",
      timeoutMs: 25,
      onFailure: (d) => { timeoutFailure = d; },
      spawn: () => {
        hungChild = createFakeChild();
        return hungChild;
      },
    }),
    null,
  );
  assert.equal(timeoutFailure?.reason, "timeout");
  assert.equal(hungChild.killCalls, 1);
  assert.equal(hungChild.stdout.destroyed, true);
  assert.equal(hungChild.unrefCalled, true);
  hungChild.emit("error", new Error("late error after settle"));
  hungChild.stdout.emit("error", new Error("late stdout error after settle"));

  const realStart = await readWindowsProcessStart(2016, {
    platform: "win32",
    timeoutMs: 5_000,
    spawn: (_exe, _args, opts) => spawn(
      process.execPath,
      ["-e", "process.stdin.resume(); process.stdin.on('end', () => process.stdout.write('2026-12-29T03:50:56.1234567Z\\r\\n'));"],
      opts,
    ),
  });
  assert.equal(realStart, Date.parse("2026-12-29T03:50:56.123Z"));

  let realTimeoutFailure = null;
  const realStartedAt = performance.now();
  const realTimedOut = await readWindowsProcessStart(2016, {
    platform: "win32",
    timeoutMs: 80,
    onFailure: (d) => { realTimeoutFailure = d; },
    spawn: (_exe, _args, opts) => spawn(process.execPath, ["-e", "setTimeout(() => {}, 10000);"], opts),
  });
  assert.equal(realTimedOut, null);
  assert.equal(realTimeoutFailure?.reason, "timeout");
  assert.ok(performance.now() - realStartedAt < 5_000, "real timed-out child should terminate promptly");
});

test("windows process start fast failures are cached once per lock wait and budget timeouts do not steal 600s locks", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-win-fail-cache-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const noPosixId = async () => null;
  const recorded = Date.parse("2026-11-07T08:00:00.000Z");

  await plantOwner(root, recorded, 120_000);
  let failCalls = 0;
  let elapsed = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {}, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => Date.now() + elapsed,
      sleep: async () => { elapsed += 2_000; },
      readWindowsProcessStart: async (_pid, opts) => {
        failCalls += 1;
        opts?.onFailure?.({ reason: "nonzero_exit", elapsedMs: 50, timeoutMs: opts?.timeoutMs ?? 5000 });
        return null;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(failCalls, 1);

  await plantOwner(root, recorded, 600_000);
  let timeoutCalls = 0;
  let passedTimeoutMs = null;
  let stolen = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { stolen = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      readWindowsProcessStart: async (_pid, opts) => {
        timeoutCalls += 1;
        passedTimeoutMs = opts?.timeoutMs;
        opts?.onFailure?.({ reason: "timeout", elapsedMs: opts?.timeoutMs, timeoutMs: opts?.timeoutMs });
        return null;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(stolen, false);
  assert.equal(timeoutCalls, 1);
  assert.ok(passedTimeoutMs > 0 && passedTimeoutMs <= 5_000, `expected bounded timeoutMs <= 5000, got ${passedTimeoutMs}`);
  assert.equal(JSON.parse(await readFile(join(lockPath(root), "owner.json"), "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  const crossBaseNow = Date.now();
  await plantOwner(root, recorded, 299_000);
  const crossOld = new Date(crossBaseNow - 299_000);
  await utimes(join(lockPath(root), "owner.json"), crossOld, crossOld);
  await utimes(lockPath(root), crossOld, crossOld);
  let crossCalls = 0;
  let crossElapsed = 0;
  let crossEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { crossEntered = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => crossBaseNow + crossElapsed,
      sleep: async () => { crossElapsed += 2_000; },
      readWindowsProcessStart: async (_pid, opts) => {
        crossCalls += 1;
        opts?.onFailure?.({ reason: "nonzero_exit", elapsedMs: 40, timeoutMs: opts?.timeoutMs ?? 5000 });
        return null;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(crossEntered, false);
  assert.equal(crossCalls, 1);

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, recorded, 120_000);
  const slowReadBase = Date.now();
  let slowReadElapsed = 0;
  let seenProbeTimeout = null;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {}, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => slowReadBase + slowReadElapsed,
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) slowReadElapsed += 4_900;
        return readFile(path, ...rest);
      },
      readWindowsProcessStart: async (_pid, opts) => {
        seenProbeTimeout = opts?.timeoutMs;
        slowReadElapsed += 150;
        opts?.onFailure?.({ reason: "timeout", elapsedMs: 100, timeoutMs: opts?.timeoutMs });
        return null;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(seenProbeTimeout, 100);

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 120_000);
  let slowElapsed = 0;
  let slowEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { slowEntered = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => Date.now() + slowElapsed,
      readWindowsProcessStart: async () => {
        slowElapsed += 6_000;
        return Date.parse("2026-12-29T00:00:00.000Z");
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(slowEntered, false);
  assert.equal(JSON.parse(await readFile(join(lockPath(root), "owner.json"), "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 120_000);
  const retryBase = Date.now();
  let retryElapsed = 0;
  let retryRenames = 0;
  let retryEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { retryEntered = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => retryBase + retryElapsed,
      sleep: async (ms) => { retryElapsed += ms; },
      readWindowsProcessStart: async () => {
        retryElapsed = 4_998;
        return Date.parse("2026-12-29T00:00:00.000Z");
      },
      rename: async (from, to) => {
        if (to.includes(".stale-")) {
          retryRenames += 1;
          throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
        }
        return rename(from, to);
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(retryEntered, false);
  assert.equal(retryRenames, 1);
  assert.equal(JSON.parse(await readFile(join(lockPath(root), "owner.json"), "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 61_000, { pid: DEAD_PID });
  const verifyBase = Date.now();
  let verifyElapsed = 0;
  let verifyReads = 0;
  let verifyRenames = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {}, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => verifyBase + verifyElapsed,
      readFile: async (path, ...rest) => {
        const data = await readFile(path, ...rest);
        if (String(path).endsWith("owner.json")) {
          verifyReads += 1;
          if (verifyReads === 2) verifyElapsed = 5_008;
        }
        return data;
      },
      rename: async (from, to) => {
        if (to.includes(".stale-")) verifyRenames += 1;
        return rename(from, to);
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(verifyRenames, 0);
  assert.equal(JSON.parse(await readFile(join(lockPath(root), "owner.json"), "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 10_000, { pid: process.pid });
  const pollBase = Date.now();
  let pollElapsed = 0;
  let pollEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { pollEntered = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => pollBase + pollElapsed,
      sleep: async () => {
        pollElapsed = 5_000;
        await rm(lockPath(root), { recursive: true, force: true });
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(pollEntered, false);
});

test("reclaim rechecks owner and heartbeat after slow probe so a replaced or refreshed lock is never stolen", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-recheck-"));
  t.after(() => rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 20 }));
  const noPosixId = async () => null;
  const ownerFile = join(lockPath(root), "owner.json");

  await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 120_000);
  let elapsed1 = 0;
  let entered1 = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered1 = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => Date.now() + elapsed1,
      sleep: async () => { elapsed1 += 6_000; },
      readWindowsProcessStart: async () => {
        await writeFile(ownerFile, JSON.stringify({
          schemaVersion: 2, ownerToken: "replacement-owner", pid: process.pid, processIdentity: null,
          acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
        }));
        return Date.parse("2026-12-29T00:00:00.000Z");
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered1, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "replacement-owner");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 600_000);
  let elapsed2 = 0;
  let entered2 = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered2 = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => Date.now() + elapsed2,
      sleep: async () => { elapsed2 += 6_000; },
      readWindowsProcessStart: async () => {
        const fresh = new Date();
        await utimes(ownerFile, fresh, fresh);
        return null;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered2, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 61_000, { pid: DEAD_PID });
  const originalStat3 = await stat(ownerFile);
  let renameAttempts = 0;
  let retrySleeps = 0;
  let retryOwnerReads = 0;
  const base3 = Date.now();
  let elapsed3 = 0;
  let entered3 = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered3 = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => base3 + elapsed3,
      sleep: async (ms) => {
        retrySleeps += 1;
        elapsed3 += retrySleeps === 1 ? ms : 6_000;
      },
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) retryOwnerReads += 1;
        return readFile(path, ...rest);
      },
      rename: async (from, to) => {
        if (to.includes(".stale-")) {
          renameAttempts += 1;
          await writeFile(ownerFile, JSON.stringify({
            schemaVersion: 2, ownerToken: "concurrent-new-owner", pid: DEAD_PID, processIdentity: null,
            acquiredAt: new Date().toISOString(), processStartedAtMs: undefined,
          }));
          await utimes(ownerFile, originalStat3.atime, originalStat3.mtime);
          throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
        }
        return rename(from, to);
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered3, false);
  assert.equal(renameAttempts, 1);
  assert.equal(retrySleeps, 2);
  assert.ok(retryOwnerReads >= 3, `expected retry snapshot verification to run within budget, reads=${retryOwnerReads}`);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "concurrent-new-owner");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 120_000);
  let readCount4 = 0;
  let elapsed4 = 0;
  let entered4 = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered4 = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => Date.now() + elapsed4,
      sleep: async () => { elapsed4 += 6_000; },
      readWindowsProcessStart: async () => Date.parse("2026-12-29T00:00:00.000Z"),
      readFile: async (path, ...rest) => {
        const content = await readFile(path, ...rest);
        if (String(path).endsWith("owner.json")) {
          readCount4 += 1;
          if (readCount4 === 2) {
            const fresh = new Date();
            await utimes(ownerFile, fresh, fresh);
          }
        }
        return content;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered4, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, Date.parse("2000-01-01T00:00:00.000Z"), 120_000);
  let readCount4b = 0;
  let elapsed4b = 0;
  let entered4b = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered4b = true; }, {
      readProcessIdentity: noPosixId,
      platform: "win32",
      now: () => Date.now() + elapsed4b,
      sleep: async () => { elapsed4b += 6_000; },
      readWindowsProcessStart: async () => Date.parse("2026-12-29T00:00:00.000Z"),
      readFile: async (path, ...rest) => {
        const oldBytes = await readFile(path, ...rest);
        if (String(path).endsWith("owner.json")) {
          readCount4b += 1;
          if (readCount4b === 2) {
            await replaceLockDir(root);
            await writeFile(ownerFile, JSON.stringify({
              schemaVersion: 2, ownerToken: "replaced-during-final-read", pid: process.pid, processIdentity: null,
              acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
            }));
          }
        }
        return oldBytes;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered4b, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "replaced-during-final-read");

  for (const mode of ["missing", "corrupt"]) {
    await rm(lockPath(root), { recursive: true, force: true });
    await mkdir(lockPath(root), { recursive: true });
    const old = new Date(Date.now() - 120_000);
    if (mode === "corrupt") {
      await writeFile(ownerFile, "{broken-json");
      await utimes(ownerFile, old, old);
    }
    await utimes(lockPath(root), old, old);
    let injected = false;
    let elapsed5 = 0;
    let entered5 = false;
    await assert.rejects(
      withSessionLock(root, "test-host", "session", async () => { entered5 = true; }, {
        platform: "win32",
        now: () => Date.now() + elapsed5,
        sleep: async () => { elapsed5 += 6_000; },
        stat: async (path) => {
          const meta = await statExact(path);
          if (!injected && mode === "missing" && path === lockPath(root)) {
            injected = true;
            await writeFile(ownerFile, JSON.stringify({
              schemaVersion: 2, ownerToken: `fresh-${mode}`, pid: process.pid, processIdentity: null,
              acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
            }));
          }
          return meta;
        },
        readFile: async (path, ...rest) => {
          const data = await readFile(path, ...rest);
          if (!injected && mode === "corrupt" && String(path).endsWith("owner.json")) {
            injected = true;
            await writeFile(ownerFile, JSON.stringify({
              schemaVersion: 2, ownerToken: `fresh-${mode}`, pid: process.pid, processIdentity: null,
              acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
            }));
          }
          return data;
        },
      }),
      /timed out waiting for the plugin session lock/,
    );
    assert.equal(entered5, false, `mode=${mode} must not reclaim once valid owner appeared`);
    assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, `fresh-${mode}`);
  }
});

test("reclaim protects unverified schemaVersion 2 locks for 5 minutes and never steals on transient owner read errors", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-unverified-v2-"));
  t.after(() => rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 20 }));
  const ownerFile = join(lockPath(root), "owner.json");

  await plantOwner(root, undefined, 120_000, { processIdentity: null });
  let elapsed1 = 0;
  let entered1 = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered1 = true; }, {
      readProcessIdentity: async () => "darwin-utc:Mon Dec 28 00:00:00 2026",
      platform: "darwin",
      now: () => Date.now() + elapsed1,
      sleep: async () => { elapsed1 += 6_000; },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered1, false);
  assert.equal((await stat(ownerFile)).isFile(), true);

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 120_000, { processIdentity: "darwin:Mon Dec 28 19:00:00 2026" });
  let elapsedMix = 0;
  let enteredMix = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { enteredMix = true; }, {
      readProcessIdentity: async () => "darwin-utc:Tue Dec 29 03:00:00 2026",
      platform: "darwin",
      now: () => Date.now() + elapsedMix,
      sleep: async () => { elapsedMix += 6_000; },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(enteredMix, false);
  assert.equal((await stat(ownerFile)).isFile(), true);

  let entered2 = false;
  let elapsed2 = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { entered2 = true; }, {
      platform: "win32",
      now: () => Date.now() + elapsed2,
      sleep: async () => { elapsed2 += 6_000; },
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
        return readFile(path, ...rest);
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(entered2, false);
  assert.equal((await stat(ownerFile)).isFile(), true);

  await rm(lockPath(root), { recursive: true, force: true });
  let discarded = false;
  let enteredWriteErr = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { enteredWriteErr = true; }, {
      platform: "win32",
      writeOwner: async () => { throw Object.assign(new Error("EEXIST: simulated owner write collision"), { code: "EEXIST" }); },
      rename: async (from, to) => {
        if (to.includes(".failed-")) discarded = true;
        return rename(from, to);
      },
    }),
    { code: "EEXIST" },
  );
  assert.equal(enteredWriteErr, false);
  assert.equal(discarded, true);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });

  await rm(lockPath(root), { recursive: true, force: true });
  let failedRenameCalls = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "unreachable", {
      platform: "win32",
      sleep: async () => {},
      writeOwner: async () => { throw Object.assign(new Error("EIO"), { code: "EIO" }); },
      rename: async (from, to) => {
        if (to.includes(".failed-")) {
          failedRenameCalls += 1;
          await replaceLockDir(root);
          await writeFile(ownerFile, JSON.stringify({
            schemaVersion: 2, ownerToken: "new-owner-during-discard", pid: process.pid, processIdentity: null,
            acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
          }));
          throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
        }
        return rename(from, to);
      },
    }),
    { code: "EIO" },
  );
  assert.equal(failedRenameCalls, 1);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "new-owner-during-discard");

  await rm(lockPath(root), { recursive: true, force: true });
  let statInitCalls = 0;
  let writeOwnerCalled = false;
  let initRaceElapsed = 0;
  let initRaceEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { initRaceEntered = true; }, {
      platform: "win32",
      now: () => Date.now() + initRaceElapsed,
      sleep: async () => { initRaceElapsed += 6_000; },
      stat: async (path) => {
        const meta = await statExact(path);
        if (path === lockPath(root) && statInitCalls === 0) {
          statInitCalls += 1;
          await replaceLockDir(root);
          await writeFile(ownerFile, JSON.stringify({
            schemaVersion: 2, ownerToken: "new-owner-before-write", pid: process.pid, processIdentity: null,
            acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
          }));
        }
        return meta;
      },
      writeOwner: async () => { writeOwnerCalled = true; },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(initRaceEntered, false);
  assert.equal(writeOwnerCalled, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "new-owner-before-write");

  await rm(lockPath(root), { recursive: true, force: true });
  let capturedOwner = null;
  await withSessionLock(root, "test-host", "session", async () => {
    capturedOwner = JSON.parse(await readFile(ownerFile, "utf8"));
  }, {
    platform: "darwin",
    readProcessIdentity: async () => "darwin-utc:Tue Dec 29 03:00:00 2026",
    readLegacyDarwinProcessIdentity: async () => "darwin:Mon Dec 28 19:00:00 2026",
  });
  assert.equal(capturedOwner.processIdentity, "darwin:Mon Dec 28 19:00:00 2026");
  assert.equal(capturedOwner.processIdentityUtc, "darwin-utc:Tue Dec 29 03:00:00 2026");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 600_000, {
    processIdentity: "darwin:Mon Dec 28 19:00:00 2026",
    processIdentityUtc: "darwin-utc:Tue Dec 29 03:00:00 2026",
  });
  let elapsedDual = 0;
  let enteredDual = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { enteredDual = true; }, {
      platform: "darwin",
      readProcessIdentity: async () => "darwin-utc:Tue Dec 29 03:00:00 2026",
      now: () => Date.now() + elapsedDual,
      sleep: async () => { elapsedDual += 6_000; },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(enteredDual, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 600_000, {
    processIdentity: "darwin:Mon Dec 28 19:00:00 2026",
  });
  let legacyProbeCalls = 0;
  let legacyPollSleeps = 0;
  let elapsedLegacyLive = 0;
  let enteredLegacyLive = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { enteredLegacyLive = true; }, {
      platform: "darwin",
      readProcessIdentity: async () => "darwin-utc:Tue Dec 29 03:00:00 2026",
      readLegacyDarwinProcessIdentity: async () => {
        legacyProbeCalls += 1;
        return legacyProbeCalls <= 2 ? "darwin:Mon Dec 28 19:00:00 2026" : null;
      },
      now: () => Date.now() + elapsedLegacyLive,
      sleep: async () => {
        legacyPollSleeps += 1;
        elapsedLegacyLive += legacyPollSleeps < 3 ? 50 : 6_000;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(enteredLegacyLive, false);
  assert.equal(legacyProbeCalls, 2);
  assert.equal(legacyPollSleeps, 3);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  let degradedOwner = null;
  await withSessionLock(root, "test-host", "session", async () => {
    degradedOwner = JSON.parse(await readFile(ownerFile, "utf8"));
  }, {
    platform: "darwin",
    readProcessIdentity: async () => "darwin-utc:Tue Dec 29 03:00:00 2026",
    readLegacyDarwinProcessIdentity: async () => null,
  });
  assert.equal(degradedOwner.schemaVersion, 1);
  assert.equal(degradedOwner.processIdentityUtc, "darwin-utc:Tue Dec 29 03:00:00 2026");
  assert.equal(degradedOwner.processIdentity, undefined);
  await plantOwner(root, undefined, 600_000, {
    schemaVersion: 1,
    processIdentity: undefined,
    processIdentityUtc: "darwin-utc:Tue Dec 29 03:00:00 2026",
  });
  let degradedElapsed = 0;
  let degradedStolen = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { degradedStolen = true; }, {
      platform: "darwin",
      readProcessIdentity: async () => "darwin-utc:Tue Dec 29 03:00:00 2026",
      now: () => Date.now() + degradedElapsed,
      sleep: async () => { degradedElapsed += 6_000; },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(degradedStolen, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "planted");

  await rm(lockPath(root), { recursive: true, force: true });
  let legacyOnlyOwner = null;
  await withSessionLock(root, "test-host", "session", async () => {
    legacyOnlyOwner = JSON.parse(await readFile(ownerFile, "utf8"));
  }, {
    platform: "darwin",
    readProcessIdentity: async () => null,
    readLegacyDarwinProcessIdentity: async () => "darwin:Mon Dec 28 19:00:00 2026",
  });
  assert.equal(legacyOnlyOwner.schemaVersion, 2);
  assert.equal(legacyOnlyOwner.processIdentity, "darwin:Mon Dec 28 19:00:00 2026");
  assert.equal(legacyOnlyOwner.processIdentityUtc, undefined);

  await rm(lockPath(root), { recursive: true, force: true });
  let discardStaleReads = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "unreachable", {
      platform: "win32",
      sleep: async () => {},
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) {
          discardStaleReads += 1;
          if (discardStaleReads <= 6) throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
          const oldBytes = await readFile(path, ...rest);
          if (discardStaleReads === 7) {
            await replaceLockDir(root);
            await writeFile(ownerFile, JSON.stringify({
              schemaVersion: 2, ownerToken: "successor-during-discard-read", pid: process.pid, processIdentity: null,
              acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
            }));
          }
          return oldBytes;
        }
        return readFile(path, ...rest);
      },
    }),
    { code: "EBUSY" },
  );
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "successor-during-discard-read");

  await rm(lockPath(root), { recursive: true, force: true });
  let swappedAndBusyOnce = false;
  let swappedBusyReads = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "unreachable", {
      platform: "win32",
      sleep: async () => {},
      writeOwner: async (ownerPath, record) => {
        if (!swappedAndBusyOnce) {
          swappedAndBusyOnce = true;
          await replaceLockDir(root);
        }
        const { createJsonDurably } = await import("../lib/atomic-file.mjs");
        const created = await createJsonDurably(ownerPath, record);
        if (!created) throw Object.assign(new Error("owner already exists"), { code: "EEXIST" });
      },
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) {
          swappedBusyReads += 1;
          if (swappedBusyReads <= 6) throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
        }
        return readFile(path, ...rest);
      },
    }),
    { code: "EBUSY" },
  );
  assert.equal(swappedBusyReads, 7);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });

  await rm(lockPath(root), { recursive: true, force: true });
  let swappedEmptyOnce = false;
  let orphanCheckElapsed = 0;
  let orphanCheckEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { orphanCheckEntered = true; }, {
      platform: "win32",
      now: () => Date.now() + orphanCheckElapsed,
      sleep: async () => { orphanCheckElapsed += 6_000; },
      writeOwner: async (ownerPath, record) => {
        if (!swappedEmptyOnce) {
          swappedEmptyOnce = true;
          await replaceLockDir(root);
        }
        const { createJsonDurably } = await import("../lib/atomic-file.mjs");
        const created = await createJsonDurably(ownerPath, record);
        if (!created) throw Object.assign(new Error("owner already exists"), { code: "EEXIST" });
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(orphanCheckEntered, false);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });

  await rm(lockPath(root), { recursive: true, force: true });
  let busyReads = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => "unreachable", {
      platform: "win32",
      sleep: async () => {},
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) {
          busyReads += 1;
          if (busyReads <= 7) throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
        }
        return readFile(path, ...rest);
      },
    }),
    { code: "EBUSY" },
  );
  assert.equal(busyReads, 8);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });

  await rm(lockPath(root), { recursive: true, force: true });
  await plantOwner(root, undefined, 120_000, { processIdentity: "darwin-utc:Mon Dec 28 00:00:00 2026" });
  const darwinBudgetBase = Date.now();
  let darwinBudgetElapsed = 0;
  let seenIdentityTimeout = null;
  let darwinCalls = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {}, {
      platform: "darwin",
      now: () => darwinBudgetBase + darwinBudgetElapsed,
      readFile: async (path, ...rest) => {
        if (String(path).endsWith("owner.json")) darwinBudgetElapsed += 4_990;
        return readFile(path, ...rest);
      },
      readProcessIdentity: async (_pid, opts) => {
        darwinCalls += 1;
        if (darwinCalls > 1) {
          seenIdentityTimeout = opts?.timeoutMs;
          darwinBudgetElapsed += 20;
        }
        return "darwin-utc:Mon Dec 28 00:00:00 2026";
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(seenIdentityTimeout, 10);

  await rm(lockPath(root), { recursive: true, force: true });
  let transientInitStatCalls = 0;
  const initRetryResult = await withSessionLock(root, "test-host", "session", async () => "acquired-after-ebusy", {
    platform: "win32",
    sleep: async () => {},
    stat: async (path) => {
      if (path === lockPath(root)) {
        transientInitStatCalls += 1;
        if (transientInitStatCalls === 3) throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
      }
      return statExact(path);
    },
  });
  assert.equal(initRetryResult, "acquired-after-ebusy");
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });

  await rm(lockPath(root), { recursive: true, force: true });
  let pauseAfterMkdir = true;
  let initRaceTwoEntered = false;
  let initRaceTwoElapsed = 0;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { initRaceTwoEntered = true; }, {
      platform: "win32",
      now: () => Date.now() + initRaceTwoElapsed,
      sleep: async () => { initRaceTwoElapsed += 6_000; },
      stat: async (path) => {
        const meta = await statExact(path);
        return meta;
      },
      writeOwner: async (ownerPath, record) => {
        if (pauseAfterMkdir) {
          pauseAfterMkdir = false;
          await writeFile(ownerPath, JSON.stringify({
            schemaVersion: 2, ownerToken: "winner-inside-same-dir", pid: process.pid, processIdentity: null,
            acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
          }));
        }
        const { createJsonDurably } = await import("../lib/atomic-file.mjs");
        const created = await createJsonDurably(ownerPath, record);
        if (!created) throw Object.assign(new Error("owner already exists"), { code: "EEXIST" });
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(initRaceTwoEntered, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "winner-inside-same-dir");

  await rm(lockPath(root), { recursive: true, force: true });
  let postCheckStatCount = 0;
  let postCheckElapsed = 0;
  let postCheckEntered = false;
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { postCheckEntered = true; }, {
      platform: "win32",
      now: () => Date.now() + postCheckElapsed,
      sleep: async () => { postCheckElapsed += 6_000; },
      stat: async (path) => {
        const meta = await statExact(path);
        if (path === lockPath(root)) {
          postCheckStatCount += 1;
          if (postCheckStatCount === 3) {
            await replaceLockDir(root);
            await writeFile(ownerFile, JSON.stringify({
              schemaVersion: 2, ownerToken: "replaced-during-postcheck", pid: process.pid, processIdentity: null,
              acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
            }));
          }
        }
        return meta;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(postCheckEntered, false);
  assert.equal(JSON.parse(await readFile(ownerFile, "utf8")).ownerToken, "replaced-during-postcheck");
});

test("on Windows releasing a lock retries transient EBUSY on reading owner.json and surfaces persistent read errors", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-release-read-retry-"));
  t.after(() => rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 20 }));

  let inRelease1 = false;
  let readCalls = 0;
  const flakyRead = async (path, ...rest) => {
    if (inRelease1 && String(path).endsWith("owner.json")) {
      readCalls += 1;
      if (readCalls <= 2) throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
    }
    return readFile(path, ...rest);
  };
  const result = await withSessionLock(root, "test-host", "session", async () => { inRelease1 = true; return "done"; }, {
    readFile: flakyRead,
    platform: "win32",
    sleep: async () => {},
  });
  assert.equal(result, "done");
  assert.equal(readCalls, 3);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });

  let inRelease2 = false;
  let persistentReads = 0;
  const alwaysBusy = async (path, ...rest) => {
    if (inRelease2 && String(path).endsWith("owner.json")) {
      persistentReads += 1;
      throw Object.assign(new Error("EPERM"), { code: "EPERM" });
    }
    return readFile(path, ...rest);
  };
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => { inRelease2 = true; return "done"; }, {
      readFile: alwaysBusy,
      platform: "win32",
      sleep: async () => {},
    }),
    { code: "EPERM" },
  );
  assert.equal(persistentReads, 6);
  assert.equal((await stat(join(lockPath(root), "owner.json"))).isFile(), true);

  await rm(lockPath(root), { recursive: true, force: true });
  let releaseRenameCalls = 0;
  const ownerPath = join(lockPath(root), "owner.json");
  const keepNewOwner = await withSessionLock(root, "test-host", "session", async () => "done", {
    platform: "win32",
    sleep: async () => {},
    rename: async (from, to) => {
      if (to.includes(".released-")) {
        releaseRenameCalls += 1;
        await writeFile(ownerPath, JSON.stringify({
          schemaVersion: 2, ownerToken: "replacement-after-ebusy", pid: process.pid, processIdentity: null,
          acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
        }));
        throw Object.assign(new Error("EBUSY"), { code: "EBUSY" });
      }
      return rename(from, to);
    },
  });
  assert.equal(keepNewOwner, "done");
  assert.equal(releaseRenameCalls, 1);
  assert.equal(JSON.parse(await readFile(ownerPath, "utf8")).ownerToken, "replacement-after-ebusy");

  await rm(lockPath(root), { recursive: true, force: true });
  let inReleaseStale = false;
  let releaseStaleRenames = 0;
  await withSessionLock(root, "test-host", "session", async () => { inReleaseStale = true; return "done"; }, {
    platform: "win32",
    sleep: async () => {},
    readFile: async (path, ...rest) => {
      const bytes = await readFile(path, ...rest);
      if (inReleaseStale && String(path).endsWith("owner.json")) {
        inReleaseStale = false;
        await replaceLockDir(root);
        await writeFile(ownerPath, JSON.stringify({
          schemaVersion: 2, ownerToken: "successor-during-release-read", pid: process.pid, processIdentity: null,
          acquiredAt: new Date().toISOString(), processStartedAtMs: Math.round(performance.timeOrigin),
        }));
      }
      return bytes;
    },
    rename: async (from, to) => {
      if (to.includes(".released-")) releaseStaleRenames += 1;
      return rename(from, to);
    },
  });
  assert.equal(releaseStaleRenames, 0);
  assert.equal(JSON.parse(await readFile(ownerPath, "utf8")).ownerToken, "successor-during-release-read");

  await rm(lockPath(root), { recursive: true, force: true });
  const realSetInterval = globalThis.setInterval;
  globalThis.setInterval = (cb, _ms, ...rest) => realSetInterval(cb, 5, ...rest);
  t.after(() => { globalThis.setInterval = realSetInterval; });
  let utimesCalls = 0;
  let utimesFinished = false;
  let callbackReturned = false;
  let releaseStatSawFinishedUtimes = null;
  let releaseRenameSawFinishedUtimes = null;
  let releaseFirstUtimes;
  const firstUtimesStarted = new Promise((resolve) => {
    releaseFirstUtimes = resolve;
  });
  let finishUtimes;
  const slowUtimesGate = new Promise((resolve) => { finishUtimes = resolve; });
  try {
    const lockedRun = withSessionLock(root, "test-host", "session", async () => {
      let heartbeatGuardTimer;
      const heartbeatGuard = new Promise((_, reject) => {
        heartbeatGuardTimer = setTimeout(() => reject(new Error("timed out waiting for heartbeat utimes")), 5_000);
      });
      heartbeatGuard.catch(() => {});
      try {
        await Promise.race([firstUtimesStarted, heartbeatGuard]);
      } finally {
        clearTimeout(heartbeatGuardTimer);
      }
      await new Promise((resolve) => setTimeout(resolve, 30));
      setTimeout(() => finishUtimes(), 20);
      callbackReturned = true;
      return "ok";
    }, {
      stat: async (path) => {
        if (callbackReturned && releaseStatSawFinishedUtimes === null) {
          releaseStatSawFinishedUtimes = utimesFinished;
        }
        return statExact(path);
      },
      rename: async (from, to) => {
        if (to.includes(".released-")) releaseRenameSawFinishedUtimes = utimesFinished;
        return rename(from, to);
      },
      utimes: async (path, atime, mtime) => {
        utimesCalls += 1;
        releaseFirstUtimes();
        await slowUtimesGate;
        const result = await utimes(path, atime, mtime);
        utimesFinished = true;
        return result;
      },
    });
    assert.equal(await lockedRun, "ok");
  } finally {
    globalThis.setInterval = realSetInterval;
  }
  assert.equal(utimesCalls, 1);
  assert.equal(releaseStatSawFinishedUtimes, true);
  assert.equal(releaseRenameSawFinishedUtimes, true);
  await assert.rejects(stat(lockPath(root)), { code: "ENOENT" });
});

test("windows process start lookup is skipped when processStartedAtMs is missing and cached across poll retries", async (t) => {
  const root = await mkdtemp(join(tmpdir(), "habitus-plugin-lock-win-cache-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const noPosixId = async () => null;
  await plantOwner(root, undefined, 120_000);
  let calls = 0;
  const spy = async () => { calls += 1; return Date.now(); };
  const restore1 = jumpClockAfterFirstRead(t);
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {}, {
      readProcessIdentity: noPosixId,
      readWindowsProcessStart: spy,
      platform: "win32",
    }),
    /timed out waiting for the plugin session lock/,
  );
  restore1();
  assert.equal(calls, 0);

  const recorded = Date.parse("2026-11-07T08:00:00.000Z");
  await plantOwner(root, recorded, 600_000);
  let pollCalls = 0;
  let pollIterations = 0;
  let pollOffset = 0;
  const pollBase = Date.now();
  const flakyStart = async () => {
    pollCalls += 1;
    return pollCalls === 1 ? recorded - 10_000 : null;
  };
  await assert.rejects(
    withSessionLock(root, "test-host", "session", async () => {}, {
      readProcessIdentity: noPosixId,
      readWindowsProcessStart: flakyStart,
      platform: "win32",
      now: () => pollBase + pollOffset,
      sleep: async () => {
        pollIterations += 1;
        pollOffset += pollIterations < 3 ? 50 : 10_000;
      },
    }),
    /timed out waiting for the plugin session lock/,
  );
  assert.equal(pollCalls, 1);
  assert.equal(pollIterations, 3);
});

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

async function statExact(targetPath) {
  const meta = await stat(targetPath, { bigint: true });
  return {
    ino: meta.ino,
    mtimeMs: Number(meta.mtimeMs) + Number(meta.mtimeNs - meta.mtimeMs * 1_000_000n) / 1e6,
  };
}

let swapSequence = 0;
const SWAP_RETRY_DELAYS_MS = [10, 20, 40, 80, 160];
async function retryTransientFs(action) {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await action();
    } catch (error) {
      if (!["EBUSY", "EPERM", "EACCES"].includes(error?.code) || attempt >= SWAP_RETRY_DELAYS_MS.length) throw error;
      await new Promise((resolve) => setTimeout(resolve, SWAP_RETRY_DELAYS_MS[attempt]));
    }
  }
}

async function replaceLockDir(root) {
  const current = lockPath(root);
  const moved = `${current}.swapped-${++swapSequence}`;
  await retryTransientFs(() => rename(current, moved));
  await retryTransientFs(() => mkdir(current, { recursive: true }));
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
