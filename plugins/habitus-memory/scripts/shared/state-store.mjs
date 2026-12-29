// GENERATED FROM plugins/memory-plugin-shared/lib. DO NOT EDIT.
import { createHash, randomUUID } from "node:crypto";
import { spawn } from "node:child_process";
import { mkdir, readFile, readdir, rename, rm, stat, utimes } from "node:fs/promises";
import { join, win32 } from "node:path";
import { createJsonDurably, replaceJsonDurably } from "./atomic-file.mjs";

const DIR_MODE = 0o700;
const LOCK_WAIT_TIMEOUT_MS = 5_000;
const LOCK_POLL_MS = 50;
const LOCK_STALE_MS = 60_000;
const LOCK_HEARTBEAT_MS = 10_000;
const LOCK_UNVERIFIED_LIVE_MAX_STALE_MS = 300_000;
const DARWIN_PS_TIMEOUT_MS = 3_000;
// 独立查询的保护上限：给 Windows PowerShell 5.1 冷启动留足余量；
// 生产环境 withSessionLock 默认仍受 LOCK_WAIT_TIMEOUT_MS（5s）剩余等锁预算约束，避免突破宿主 Stop（15s）/ UserPromptSubmit（30s）超时
export const WINDOWS_PROCESS_START_TIMEOUT_MS = 20_000;
const PROBE_MAX_OUTPUT_BYTES = 4096;
const PROBE_KILL_GRACE_MS = 200;
const WINDOWS_MAX_PID = 2_147_483_647;
// Windows 上锁目录里有文件正被打开（别的进程在读 owner.json、杀毒软件在扫）时，改名这个目录会被拒（EPERM / EACCES / EBUSY），
// 稍等就好；POSIX 上这几个码是真的没权限，不重试
const WINDOWS_TRANSIENT_RENAME_CODES = ["EPERM", "EACCES", "EBUSY"];
const RELEASE_RENAME_RETRY_DELAYS_MS = [10, 20, 40, 80, 160];
// 改名成功后锁已经放了 / 收了，隔离目录删不掉只剩一个不会被读到的残留目录：rm 自己按这组参数退避重试，用完也不让调用失败
const QUARANTINE_RM_MAX_RETRIES = 5;
const QUARANTINE_RM_RETRY_DELAY_MS = 20;
const WINDOWS_ISO_UTC = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,7}))?Z$/;
const WINDOWS_DRIVE_ROOT = /^[a-zA-Z]:[\\/]/;
let cachedSelfIdentity = null;
let cachedSelfLegacyDarwinIdentity = null;

export function sessionKey(host, nativeSessionId) {
  return createHash("sha256").update(`${host}\n${nativeSessionId}`).digest("hex");
}

function paths(root, host, nativeSessionId) {
  const key = sessionKey(host, nativeSessionId);
  const directory = join(root, "sessions", host);
  const lock = join(directory, `${key}.lock`);
  return { key, directory, state: join(directory, `${key}.json`), lock, owner: join(lock, "owner.json") };
}

function validateState(value) {
  if (![2, 3].includes(value?.schemaVersion)) throw new Error("unsupported plugin state schema");
  if (typeof value.nativeSessionId !== "string" || !value.nativeSessionId) throw new Error("plugin state session is invalid");
  if (!Number.isSafeInteger(value.nextSequence) || value.nextSequence < 0) throw new Error("plugin state sequence is invalid");
  if (value.acknowledgedTranscriptCursor != null && ![1, 2, 3].includes(value.acknowledgedTranscriptCursor.schemaVersion)) {
    throw new Error("plugin transcript cursor schema is invalid");
  }
  if (value.schemaVersion === 2) {
    if (!Array.isArray(value.injectionDigests) || value.injectionDigests.some((item) => !/^[0-9a-f]{64}$/.test(item))) {
      throw new Error("plugin injection receipts are invalid");
    }
    const { injectionDigests: _legacy, ...rest } = value;
    return {
      ...rest,
      schemaVersion: 3,
      injectionReceipts: value.injectionDigests.map((digest) => ({ nonce: null, digest })),
    };
  }
  if (!Array.isArray(value.injectionReceipts) || value.injectionReceipts.some((item) => (
    !item
    || (item.nonce !== null && !/^[0-9a-f]{32}$/.test(item.nonce || ""))
    || !/^[0-9a-f]{64}$/.test(item.digest || "")
  ))) {
    throw new Error("plugin injection receipts are invalid");
  }
  if (value.pendingInjectionNonces != null && (!Array.isArray(value.pendingInjectionNonces) || value.pendingInjectionNonces.some((nonce) => (
    typeof nonce !== "string" || !/^[0-9a-f]{32}$/.test(nonce)
  )))) {
    throw new Error("plugin pending injection nonces are invalid");
  }
  // 取过的提醒（只为去重与运维日志）：可缺省；有就得是 {request_id, claimed_at} 的清单
  if (value.remindersClaimed != null && (!Array.isArray(value.remindersClaimed) || value.remindersClaimed.some((item) => (
    !item || typeof item.request_id !== "string" || typeof item.claimed_at !== "string"
  )))) {
    throw new Error("plugin claimed reminders are invalid");
  }
  return value;
}

export async function readState(root, host, nativeSessionId) {
  const target = paths(root, host, nativeSessionId).state;
  try { return validateState(JSON.parse(await readFile(target, "utf8"))); }
  catch (error) { if (error?.code === "ENOENT") return null; throw error; }
}

export async function stateModifiedAt(root, host, nativeSessionId) {
  try { return (await stat(paths(root, host, nativeSessionId).state)).mtimeMs; }
  catch (error) { if (error?.code === "ENOENT") return null; throw error; }
}

export async function removeState(root, host, nativeSessionId) {
  await rm(paths(root, host, nativeSessionId).state, { force: true });
}

export async function listStateSessions(root, host) {
  const directory = join(root, "sessions", host);
  let names;
  try { names = await readdir(directory); }
  catch (error) { if (error?.code === "ENOENT") return []; throw error; }
  const sessions = [];
  for (const name of names.filter((value) => /^[0-9a-f]{64}\.json$/.test(value))) {
    try {
      const value = JSON.parse(await readFile(join(directory, name), "utf8"));
      if (typeof value?.nativeSessionId === "string" && value.nativeSessionId) sessions.push(value.nativeSessionId);
    } catch (error) { if (error?.code !== "ENOENT" && !(error instanceof SyntaxError)) throw error; }
  }
  return sessions.sort();
}

async function eachState(root, visit) {
  const sessionsRoot = join(root, "sessions");
  let hosts;
  try { hosts = await readdir(sessionsRoot, { withFileTypes: true }); }
  catch (error) { if (error?.code === "ENOENT") return; throw error; }
  for (const host of hosts.filter((entry) => entry.isDirectory()).map((entry) => entry.name).sort()) {
    for (const nativeSessionId of await listStateSessions(root, host)) {
      let state;
      try { state = await readState(root, host, nativeSessionId); } catch { continue; }
      if (state != null) visit(host, nativeSessionId, state);
    }
  }
}

// 最近一次读转写失败、之后还没读成功过的会话（plugin-core 的 enqueueCapture 记下 captureFailure）：给 doctor 列
export async function listCaptureFailures(root) {
  const failures = [];
  await eachState(root, (host, nativeSessionId, state) => {
    const failure = state.captureFailure;
    if (failure != null) {
      failures.push({ host, nativeSessionId, reason: String(failure.reason), since: String(failure.since ?? failure.at), at: String(failure.at) });
    }
  });
  return failures;
}

// 原样超过读取额度、跳过没读的转写行（plugin-core 记在 skippedTranscriptLines，每个会话留最近几条）：给 doctor 列
export async function listSkippedTranscriptLines(root) {
  const skipped = [];
  await eachState(root, (host, nativeSessionId, state) => {
    for (const line of Array.isArray(state.skippedTranscriptLines) ? state.skippedTranscriptLines : []) {
      skipped.push({ host, nativeSessionId, lineCount: Number(line?.lineCount), bytes: Number(line?.bytes), at: String(line?.at) });
    }
  });
  return skipped;
}

export async function writeState(root, host, nativeSessionId, value) {
  const target = paths(root, host, nativeSessionId);
  await mkdir(target.directory, { recursive: true, mode: DIR_MODE });
  await replaceJsonDurably(target.state, { ...value, schemaVersion: 3 });
}

// io 只给测试换掉锁目录的改名、删除、读 owner.json、平台判断、时钟与 Windows 进程启动时刻读法；平时不传
export async function withSessionLock(root, host, nativeSessionId, callback, io = {}) {
  const lockIo = {
    rename: io.rename ?? rename,
    rm: io.rm ?? rm,
    readFile: io.readFile ?? readFile,
    stat: io.stat ?? statLockEntry,
    utimes: io.utimes ?? utimes,
    writeOwner: io.writeOwner ?? createOwnerExclusively,
    platform: io.platform ?? process.platform,
    readProcessIdentity: io.readProcessIdentity ?? readProcessIdentity,
    readLegacyDarwinProcessIdentity: io.readLegacyDarwinProcessIdentity
      ?? (io.readProcessIdentity ? async () => null : readLegacyDarwinProcessIdentity),
    readWindowsProcessStart: io.readWindowsProcessStart ?? readWindowsProcessStart,
    waitMs: io.waitMs ?? LOCK_WAIT_TIMEOUT_MS,
    now: io.now ?? Date.now,
    sleep: io.sleep ?? ((ms) => new Promise((resolve) => setTimeout(resolve, ms))),
  };
  const target = paths(root, host, nativeSessionId);
  await mkdir(target.directory, { recursive: true, mode: DIR_MODE });
  const processIdentity = await lockIo.readProcessIdentity(process.pid);
  const legacyDarwinIdentity = lockIo.platform === "darwin"
    ? await lockIo.readLegacyDarwinProcessIdentity(process.pid)
    : null;
  const deadline = lockIo.now() + lockIo.waitMs;
  // 同一次等锁循环内按 (ownerToken, pid, processStartedAtMs) 缓存已核验过的 Windows 进程启动时刻（含非预算超时失败），
  // 并缓存已证实存活的 (ownerToken, pid) 持锁者，避免 50ms 轮询反复拉起 PowerShell / ps 或因后续偶发返回 null 误抢活锁
  const windowsStartCache = new Map();
  const verifiedHolders = new Set();
  let ownerToken;
  let attempt = 0;
  while (true) {
    if (attempt > 0 && lockIo.now() >= deadline) {
      throw new Error("timed out waiting for the plugin session lock");
    }
    attempt += 1;
    ownerToken = randomUUID();
    let created = false;
    let createdMeta = null;
    try {
      await mkdir(target.lock, { mode: DIR_MODE });
      created = true;
      createdMeta = await statWithWindowsRetry(target.lock, lockIo);
      // 写 owner.json 前核对锁目录仍是自己刚建的空目录（防止 mkdir 后卡顿被别人按陈旧回收重建时写入新主目录）
      if (!(await verifyUninitializedLockDir(target, createdMeta, lockIo))) {
        created = false;
        throw Object.assign(new Error("lock directory replaced before initialization"), { code: "EEXIST" });
      }
      const hasDarwinUtc = lockIo.platform === "darwin"
        && typeof processIdentity === "string"
        && processIdentity.startsWith("darwin-utc:");
      // macOS 升级过渡期：
      // - 同时取到 legacy darwin: 与 darwin-utc: 时写 schemaVersion 2 双字段（新旧争锁方皆可精确核验）；
      // - 仅取到 legacy darwin:（UTC 探测偶发失败）时仍保留 legacy processIdentity（新旧争锁方皆可按旧口径识别活锁）；
      // - 未取到 legacy darwin:（仅取到 darwin-utc: 或两路都失败）时降级写 schemaVersion 1（带可选 processIdentityUtc），
      //   旧版争锁方按 schemaVersion 1 保守等满 5 分钟不误抢，新版争锁方仍可按 processIdentityUtc 精确核验
      const ownerRecord = lockIo.platform === "darwin" && !legacyDarwinIdentity
        ? {
          schemaVersion: 1,
          ownerToken,
          pid: process.pid,
          ...(hasDarwinUtc ? { processIdentityUtc: processIdentity } : {}),
          acquiredAt: new Date().toISOString(),
        }
        : {
          schemaVersion: 2,
          ownerToken,
          pid: process.pid,
          processIdentity: legacyDarwinIdentity ?? processIdentity,
          ...(hasDarwinUtc ? { processIdentityUtc: processIdentity } : {}),
          acquiredAt: new Date().toISOString(),
          // Windows 没有 /proc 与 ps：记下本进程启动时刻（Node 启动时取的墙钟，之后时钟怎么拨都不变），
          // 争锁方拿内核记录的同一 pid 启动时刻来比；不必每次拿锁都起 PowerShell。
          ...(lockIo.platform === "win32" ? { processStartedAtMs: Math.round(performance.timeOrigin) } : {}),
        };
      try {
        // 用 createJsonDurably（硬链接独占创建）绝不覆写已存在的 owner.json：即使两路同时进入同一个新建目录，
        // 内核保证至多一路成功，败者拿 EEXIST 退回争锁循环而不覆写胜者
        await lockIo.writeOwner(target.owner, ownerRecord);
      } catch (writeError) {
        if (writeError?.code === "EEXIST" && (await anotherOwnerHoldsLock(target, ownerToken, createdMeta, lockIo))) {
          created = false;
        }
        throw writeError;
      }
      // 写完 owner.json 后用前后 stat(lock) 夹住 readFile(owner.json) 核验目录 inode 与 ownerToken 仍归自己；
      // 瞬态 Windows EBUSY/EPERM 自动退避重试，重试用尽则抛错并走 discardUninitializedLock 清理，绝不遗留自锁死锁；
      // 若目录在预检后被替换为另一个空目录、我们的 ownerToken 落进了新目录，则按 ownerToken 回收后再退回争锁循环
      const verification = await verifyInitializedLockDir(target, ownerToken, createdMeta, lockIo);
      if (verification === "owned_in_replaced_dir") {
        created = false;
        await releaseOwnedLock(target, ownerToken, lockIo).catch(() => {});
        throw Object.assign(new Error("lock directory replaced during initialization"), { code: "EEXIST" });
      }
      if (verification !== "verified") {
        created = false;
        throw Object.assign(new Error("lock directory replaced during initialization"), { code: "EEXIST" });
      }
      break;
    } catch (error) {
      if (created || error?.code !== "EEXIST") {
        if (created) await discardUninitializedLock(target, ownerToken, createdMeta, lockIo);
        throw error;
      }
      const outcome = await reclaimAbandonedLock(target, ownerToken, lockIo, windowsStartCache, deadline, verifiedHolders);
      if (outcome === "reclaimed") {
        if (lockIo.now() >= deadline) throw new Error("timed out waiting for the plugin session lock");
        continue;
      }
      if (outcome === "budget_exhausted") throw new Error("timed out waiting for the plugin session lock");
      const nowMs = lockIo.now();
      if (nowMs >= deadline) throw new Error("timed out waiting for the plugin session lock");
      await lockIo.sleep(Math.min(LOCK_POLL_MS, Math.max(1, deadline - nowMs)));
    }
  }
  let heartbeatFailure;
  let heartbeatStopped = false;
  let inFlightHeartbeat = null;
  const heartbeat = setInterval(() => {
    // 串行化心跳刷新：上一轮 utimes 未结束时绝不并发起第二轮，避免放锁时有遗漏的旧 utimes 修改 owner.json mtimeMs
    if (heartbeatStopped || inFlightHeartbeat !== null) return;
    const now = new Date();
    const task = lockIo.utimes(target.owner, now, now)
      .catch((error) => { heartbeatFailure = error; })
      .finally(() => { if (inFlightHeartbeat === task) inFlightHeartbeat = null; });
    inFlightHeartbeat = task;
  }, LOCK_HEARTBEAT_MS);
  heartbeat.unref?.();
  try {
    const result = await callback();
    heartbeatStopped = true;
    clearInterval(heartbeat);
    await inFlightHeartbeat;
    if (heartbeatFailure) throw new Error("plugin session lock heartbeat failed", { cause: heartbeatFailure });
    return result;
  } finally {
    heartbeatStopped = true;
    clearInterval(heartbeat);
    await inFlightHeartbeat;
    await releaseOwnedLock(target, ownerToken, lockIo);
  }
}

function isWindowsTransientRename(error, platform) {
  return platform === "win32" && WINDOWS_TRANSIENT_RENAME_CODES.includes(error?.code);
}

async function createOwnerExclusively(target, value) {
  const created = await createJsonDurably(target, value);
  if (!created) throw Object.assign(new Error("plugin session lock owner already exists"), { code: "EEXIST" });
}

async function statLockEntry(targetPath) {
  const meta = await stat(targetPath, { bigint: true });
  return {
    ino: meta.ino,
    mtimeMs: Number(meta.mtimeMs) + Number(meta.mtimeNs - meta.mtimeMs * 1_000_000n) / 1e6,
  };
}

async function statWithWindowsRetry(targetPath, lockIo) {
  for (let attempt = 0; ; attempt += 1) {
    try { return await lockIo.stat(targetPath); }
    catch (error) {
      if (!isWindowsTransientRename(error, lockIo.platform) || attempt >= RELEASE_RENAME_RETRY_DELAYS_MS.length) throw error;
      await lockIo.sleep(RELEASE_RENAME_RETRY_DELAYS_MS[attempt]);
    }
  }
}

function dirInodeMatches(meta, expected) {
  if (!meta || !expected) return false;
  if (expected.ino != null && meta.ino != null && meta.ino !== expected.ino) return false;
  return true;
}

async function verifyUninitializedLockDir(target, createdMeta, lockIo) {
  let lockMeta;
  try { lockMeta = await statWithWindowsRetry(target.lock, lockIo); }
  catch (error) {
    if (error?.code === "ENOENT") return false;
    throw error;
  }
  if (!dirInodeMatches(lockMeta, createdMeta)) return false;
  try {
    await statWithWindowsRetry(target.owner, lockIo);
    return false;
  } catch (error) {
    if (error?.code === "ENOENT") return true;
    throw error;
  }
}

async function anotherOwnerHoldsLock(target, ownerToken, createdMeta, lockIo) {
  try {
    const lockMeta = await statWithWindowsRetry(target.lock, lockIo);
    if (!dirInodeMatches(lockMeta, createdMeta)) return true;
  } catch (error) {
    if (error?.code === "ENOENT") return true;
    return false;
  }
  try {
    const raw = await readOwnerWithWindowsRetry(target.owner, lockIo);
    const owner = JSON.parse(raw);
    return typeof owner?.ownerToken === "string" && owner.ownerToken !== ownerToken;
  } catch {
    return false;
  }
}

async function verifyInitializedLockDir(target, ownerToken, createdMeta, lockIo) {
  let beforeMeta;
  try { beforeMeta = await statWithWindowsRetry(target.lock, lockIo); }
  catch (error) {
    if (error?.code === "ENOENT") return "lost";
    throw error;
  }
  let raw;
  try { raw = await readOwnerWithWindowsRetry(target.owner, lockIo); }
  catch (error) {
    if (error?.code === "ENOENT") return "lost";
    throw error;
  }
  let owner;
  try { owner = JSON.parse(raw); }
  catch { return "lost"; }
  const tokenMatches = owner?.ownerToken === ownerToken;
  let afterMeta;
  try { afterMeta = await statWithWindowsRetry(target.lock, lockIo); }
  catch (error) {
    if (error?.code === "ENOENT") return "lost";
    throw error;
  }
  if (dirInodeMatches(beforeMeta, createdMeta) && dirInodeMatches(afterMeta, createdMeta)) {
    return tokenMatches ? "verified" : "lost";
  }
  // 目录 inode 已变但我们的 ownerToken 写进了替换目录：必须由调用方按 ownerToken 清理，防止遗留自持孤儿锁
  return tokenMatches ? "owned_in_replaced_dir" : "lost";
}

// 用前后双 stat（lock 目录 inode + owner.json inode/mtimeMs）夹住 readFile(owner.json)，
// 挡住读盘挂起期间被接替者换锁却返回旧字节的过期所有权误判
async function verifyOwnerTokenStillCurrent(target, ownerToken, lockIo) {
  let beforeLock;
  let beforeOwner;
  try {
    beforeLock = await statWithWindowsRetry(target.lock, lockIo);
    beforeOwner = await statWithWindowsRetry(target.owner, lockIo);
  } catch (error) {
    if (error?.code === "ENOENT") return "missing";
    throw error;
  }
  let raw;
  try { raw = await readOwnerWithWindowsRetry(target.owner, lockIo); }
  catch (error) {
    if (error?.code === "ENOENT") return "missing";
    throw error;
  }
  let afterLock;
  let afterOwner;
  try {
    afterLock = await statWithWindowsRetry(target.lock, lockIo);
    afterOwner = await statWithWindowsRetry(target.owner, lockIo);
  } catch (error) {
    if (error?.code === "ENOENT") return "missing";
    throw error;
  }
  if (!dirInodeMatches(afterLock, beforeLock)) return "changed";
  if (afterOwner.mtimeMs !== beforeOwner.mtimeMs || !dirInodeMatches(afterOwner, beforeOwner)) return "changed";
  let owner;
  try { owner = JSON.parse(raw); }
  catch { return "invalid"; }
  return [1, 2].includes(owner?.schemaVersion) && owner.ownerToken === ownerToken ? "owned" : "changed";
}

async function canDiscardUninitializedLock(target, ownerToken, createdMeta, lockIo) {
  if (!createdMeta) return false;
  let status;
  try { status = await verifyOwnerTokenStillCurrent(target, ownerToken, lockIo); }
  catch { return false; }
  if (status === "owned") return true;
  if (status !== "missing") return false;
  // 还没写出 owner.json：只有目录仍是我们刚建出的同一 inode 且 owner.json 确实仍不存在，才允许清理
  try {
    const lockMeta = await statWithWindowsRetry(target.lock, lockIo);
    if (!dirInodeMatches(lockMeta, createdMeta)) return false;
  } catch {
    return false;
  }
  try {
    await statWithWindowsRetry(target.owner, lockIo);
    return false;
  } catch (error) {
    return error?.code === "ENOENT";
  }
}

async function discardUninitializedLock(target, ownerToken, createdMeta, lockIo) {
  if (!createdMeta) return;
  const quarantine = `${target.lock}.failed-${ownerToken}`;
  const verifyStillOurs = () => canDiscardUninitializedLock(target, ownerToken, createdMeta, lockIo);
  try {
    const renamed = await renameWithWindowsRetry(target.lock, quarantine, lockIo, verifyStillOurs);
    if (!renamed) return;
  } catch {
    return;
  }
  await removeQuarantine(quarantine, lockIo);
}

// 只在隔离目录改名成功之后调：锁这时已经不在原地了，删不掉（Windows 上被杀毒软件或还没关的句柄占着）不算这次拿锁 / 放锁失败
async function removeQuarantine(quarantine, lockIo) {
  try {
    await lockIo.rm(quarantine, {
      recursive: true, force: true, maxRetries: QUARANTINE_RM_MAX_RETRIES, retryDelay: QUARANTINE_RM_RETRY_DELAY_MS,
    });
  } catch {}
}

async function renameWithWindowsRetry(from, to, lockIo, beforeRename = null) {
  for (let attempt = 0; ; attempt += 1) {
    if (beforeRename && !(await beforeRename(attempt))) return false;
    try { await lockIo.rename(from, to); return true; }
    catch (error) {
      if (!isWindowsTransientRename(error, lockIo.platform) || attempt >= RELEASE_RENAME_RETRY_DELAYS_MS.length) throw error;
      await lockIo.sleep(RELEASE_RENAME_RETRY_DELAYS_MS[attempt]);
    }
  }
}

async function readOwnerWithWindowsRetry(ownerPath, lockIo) {
  for (let attempt = 0; ; attempt += 1) {
    try { return await lockIo.readFile(ownerPath, "utf8"); }
    catch (error) {
      if (!isWindowsTransientRename(error, lockIo.platform) || attempt >= RELEASE_RENAME_RETRY_DELAYS_MS.length) throw error;
      await lockIo.sleep(RELEASE_RENAME_RETRY_DELAYS_MS[attempt]);
    }
  }
}

function ownerIdentityMatches(left, right) {
  return left?.schemaVersion === right?.schemaVersion
    && left?.ownerToken === right?.ownerToken
    && left?.pid === right?.pid
    && left?.processIdentity === right?.processIdentity
    && left?.processIdentityUtc === right?.processIdentityUtc
    && left?.processStartedAtMs === right?.processStartedAtMs;
}

function statMatchesSnapshot(meta, snapshot) {
  if (meta.mtimeMs !== snapshot.mtimeMs) return false;
  if (snapshot.ino != null && meta.ino != null && meta.ino !== snapshot.ino) return false;
  return true;
}

// 慢查询（PowerShell / ps）或 Windows 改名重试期间，原锁可能已被别人收走重建或原主恢复了心跳：
// 用前后两次 stat（mtimeMs + ino）夹住 readFile 复核，挡住复核读期间的心跳刷新与新主替换；
// 受限于文件系统 rename 非条件原子语义，这是目录锁协议下可达到的最强核验
async function snapshotMatchesCurrent(target, snapshot, lockIo) {
  if (snapshot.ownerState === "missing") {
    try {
      await lockIo.stat(target.owner);
      return false;
    } catch (error) {
      if (error?.code !== "ENOENT") return false;
    }
    try {
      const lockMeta = await lockIo.stat(target.lock);
      return statMatchesSnapshot(lockMeta, snapshot);
    } catch {
      return false;
    }
  }
  let beforeMeta;
  try { beforeMeta = await lockIo.stat(target.owner); }
  catch { return false; }
  if (!statMatchesSnapshot(beforeMeta, snapshot)) return false;
  let raw;
  try { raw = await lockIo.readFile(target.owner, "utf8"); }
  catch { return false; }
  let afterMeta;
  try { afterMeta = await lockIo.stat(target.owner); }
  catch { return false; }
  if (!statMatchesSnapshot(afterMeta, snapshot)) return false;
  let current;
  try { current = JSON.parse(raw); }
  catch { return snapshot.ownerState === "corrupt"; }
  if (snapshot.ownerState !== "valid") return false;
  return ownerIdentityMatches(snapshot.owner, current);
}

function processIdentityScheme(value) {
  if (typeof value !== "string") return null;
  const separator = value.indexOf(":");
  return separator > 0 ? value.slice(0, separator) : null;
}

async function cachedWindowsProcessStart(owner, lockIo, cache, staleAge, deadline) {
  if (!Number.isFinite(owner.processStartedAtMs)) {
    return { startedAtMs: null, budgetExhausted: false, failedAtStaleAge: staleAge };
  }
  const key = `${owner.ownerToken ?? ""}:${owner.pid}:${owner.processStartedAtMs}`;
  if (cache.has(key)) return cache.get(key);
  // 现查当前剩余预算，避免前面读 owner.json 或查进程身份的慢 I/O 把预算吃掉后仍给子进程开出过期超时
  const remainingMs = Math.floor(deadline - lockIo.now());
  if (remainingMs <= 0) return { startedAtMs: null, budgetExhausted: true, failedAtStaleAge: staleAge };
  const timeoutMs = Math.min(WINDOWS_PROCESS_START_TIMEOUT_MS, remainingMs);
  let failure = null;
  const started = await lockIo.readWindowsProcessStart(owner.pid, {
    timeoutMs,
    onFailure: (detail) => { failure = detail; },
  });
  if (Number.isFinite(started)) {
    const entry = { startedAtMs: started, budgetExhausted: false, failedAtStaleAge: staleAge };
    cache.set(key, entry);
    return entry;
  }
  // 因等锁剩余预算不足而中止的超时不能视作“已核验失败”去放行 300s 兜底回收
  const budgetTruncatedTimeout = failure?.reason === "budget_exhausted"
    || (failure?.reason === "timeout" && timeoutMs < WINDOWS_PROCESS_START_TIMEOUT_MS);
  if (budgetTruncatedTimeout || lockIo.now() >= deadline) {
    return { startedAtMs: null, budgetExhausted: true, failedAtStaleAge: staleAge };
  }
  const entry = { startedAtMs: null, budgetExhausted: false, failedAtStaleAge: staleAge };
  cache.set(key, entry);
  return entry;
}

async function reclaimAbandonedLock(
  target,
  contenderToken,
  lockIo,
  windowsStartCache = new Map(),
  deadline = Infinity,
  verifiedHolders = new Set(),
) {
  let metadata;
  let ownerExists = true;
  try { metadata = await lockIo.stat(target.owner); }
  catch (error) {
    if (error?.code !== "ENOENT") return "busy";
    ownerExists = false;
    try { metadata = await lockIo.stat(target.lock); } catch { return "busy"; }
  }
  const nowMs = lockIo.now();
  const staleAge = nowMs - metadata.mtimeMs;
  // 心跳仍新鲜的锁不论持有者是谁都不回收；先判它，正常争锁就不必打开 owner.json（Windows 上开着它会挡住持锁者改名放锁），
  // 也不必去查进程身份（Windows 上那要起一次 PowerShell）。
  if (staleAge <= LOCK_STALE_MS) return "busy";
  let owner;
  let ownerState = "missing";
  if (ownerExists) {
    let raw;
    try { raw = await lockIo.readFile(target.owner, "utf8"); }
    catch {
      // stat 时 owner.json 还在、读的时候不见或被占用（Windows 瞬态 EPERM/EBUSY），说明锁正在变化：保守放弃本轮回收
      return "busy";
    }
    try {
      owner = JSON.parse(raw);
      ownerState = "valid";
    } catch {
      ownerState = "corrupt";
    }
  }
  const snapshot = { ownerState, mtimeMs: metadata.mtimeMs, ino: metadata.ino ?? null, owner };
  const hasVerifiableOwner = (owner?.schemaVersion === 2 || (owner?.schemaVersion === 1 && typeof owner?.processIdentityUtc === "string"));
  if (hasVerifiableOwner && processIsAlive(owner.pid)) {
    const holderKey = `${owner.ownerToken ?? ""}:${owner.pid}`;
    // 同一次等锁循环内已经证实存活的持锁者直接放过，防止后续轮询偶发返回 null 把活锁误抢
    if (verifiedHolders.has(holderKey)) return "busy";
    let identityOptions;
    if (Number.isFinite(deadline)) {
      const remainingMs = Math.floor(deadline - lockIo.now());
      if (remainingMs <= 0) return "budget_exhausted";
      identityOptions = { timeoutMs: Math.min(DARWIN_PS_TIMEOUT_MS, remainingMs) };
    }
    const currentIdentity = await lockIo.readProcessIdentity(owner.pid, identityOptions);
    let verdict = null;
    let unverifiedStaleAge = staleAge;
    const currentScheme = processIdentityScheme(currentIdentity);
    const comparableOwnerIdentity = currentScheme === "darwin-utc" && typeof owner.processIdentityUtc === "string"
      ? owner.processIdentityUtc
      : owner.processIdentity;
    const ownerScheme = processIdentityScheme(comparableOwnerIdentity);
    // 只有两边的进程身份格式前缀一致（例如同为 linux 或同为 darwin-utc）才直接比较；
    // 升级过渡期老版本写的本地时区 darwin: 与新版本 darwin-utc: 视为无法直接核验，走 5 分钟保守等待而非误判复用
    if (ownerScheme !== null && ownerScheme === currentScheme) {
      verdict = currentIdentity === comparableOwnerIdentity ? "holder" : "reused";
    } else if (ownerScheme === "darwin" && lockIo.platform === "darwin") {
      // 升级过渡期：旧版持锁者只写了本地时区 darwin:（无 processIdentityUtc），即便超过 300s 也必须先比对一次旧口径，
      // 一致则确认为活锁绝不误抢；不一致时仍保守按无法核验（verdict = null）处理，避免跨时区误判复用
      let legacyOptions;
      if (Number.isFinite(deadline)) {
        const legacyRemainingMs = Math.floor(deadline - lockIo.now());
        if (legacyRemainingMs <= 0) return "budget_exhausted";
        legacyOptions = { timeoutMs: Math.min(DARWIN_PS_TIMEOUT_MS, legacyRemainingMs) };
      }
      const currentLegacy = await lockIo.readLegacyDarwinProcessIdentity(owner.pid, legacyOptions);
      if (currentLegacy !== null && currentLegacy === owner.processIdentity) verdict = "holder";
    } else if (currentIdentity === null && Number.isFinite(owner.processStartedAtMs)) {
      const lookup = await cachedWindowsProcessStart(owner, lockIo, windowsStartCache, staleAge, deadline);
      if (lookup.budgetExhausted) return "budget_exhausted";
      verdict = windowsOwnerVerdict(lookup.startedAtMs, owner.processStartedAtMs);
      if (verdict === null && Number.isFinite(lookup.failedAtStaleAge)) {
        unverifiedStaleAge = Math.min(staleAge, lookup.failedAtStaleAge);
      }
    }
    if (verdict === "holder") {
      verifiedHolders.add(holderKey);
      return "busy";
    }
    // 若查询期间原进程已经退出，则直接按死锁回收；仍在跑且无法核验时保守等待满 5 分钟。
    if (verdict === null && processIsAlive(owner.pid) && unverifiedStaleAge <= LOCK_UNVERIFIED_LIVE_MAX_STALE_MS) {
      return "busy";
    }
  } else if (owner?.schemaVersion === 1 && processIsAlive(owner.pid)) {
    if (staleAge <= LOCK_UNVERIFIED_LIVE_MAX_STALE_MS) return "busy";
  }
  if (Number.isFinite(deadline) && lockIo.now() >= deadline) return "budget_exhausted";
  const quarantine = `${target.lock}.stale-${contenderToken}`;
  let budgetExceeded = false;
  const verifyBeforeRename = async () => {
    if (Number.isFinite(deadline) && lockIo.now() >= deadline) {
      budgetExceeded = true;
      return false;
    }
    const matches = await snapshotMatchesCurrent(target, snapshot, lockIo);
    if (!matches) return false;
    // 异步复核（stat / readFile）本身可能耗尽剩余预算：改名前必须再核一次截止时间，避免超时后仍执行破坏性改名
    if (Number.isFinite(deadline) && lockIo.now() >= deadline) {
      budgetExceeded = true;
      return false;
    }
    return true;
  };
  try {
    const renamed = await renameWithWindowsRetry(target.lock, quarantine, lockIo, verifyBeforeRename);
    if (!renamed) return budgetExceeded ? "budget_exhausted" : "busy";
  } catch (error) {
    // Windows 上重试用完仍改不了名同"抢输了"：外层的等锁循环会再试到截止为止
    if (["ENOENT", "EEXIST", "ENOTEMPTY"].includes(error?.code) || isWindowsTransientRename(error, lockIo.platform)) return "busy";
    throw error;
  }
  await removeQuarantine(quarantine, lockIo);
  return "reclaimed";
}

function processIsAlive(pid) {
  if (!Number.isSafeInteger(pid) || pid <= 0) return false;
  try { process.kill(pid, 0); return true; }
  catch (error) { return error?.code === "EPERM"; }
}

function runProcessProbe(executable, args, {
  timeoutMs,
  maxOutputBytes = PROBE_MAX_OUTPUT_BYTES,
  env,
  windowsHide = false,
  spawnImpl = spawn,
}) {
  const startedAt = performance.now();
  const elapsed = () => Math.round(performance.now() - startedAt);
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    return Promise.resolve({ ok: false, reason: "budget_exhausted", elapsedMs: 0, timeoutMs, exitCode: null, signal: null, stdoutBytes: 0 });
  }
  let child;
  try {
    // 用 spawn 显式将 stdin / stderr 接到 ignore（Windows 上绑定到 NUL）：execFile 会静默忽略 stdio 选项并留下打开的 stdin 管道，
    // 既可能触发 Windows PowerShell 5.1 等待 stdin 卡顿，也会把无用的 stderr 算进 maxBuffer 甚至填满管道死锁
    child = spawnImpl(executable, args, {
      shell: false,
      stdio: ["ignore", "pipe", "ignore"],
      windowsHide,
      ...(env ? { env } : {}),
    });
  } catch (error) {
    return Promise.resolve({ ok: false, reason: "spawn_error", elapsedMs: elapsed(), timeoutMs, exitCode: null, signal: null, stdoutBytes: 0, error });
  }
  if (!child || !child.stdout) {
    // Node 在 EMFILE / ENFILE 下会返回 stdout=null 的 ChildProcess 并异步派发 error：必须先挂 error 监听避免未捕获崩溃
    if (typeof child?.on === "function") child.on("error", () => {});
    try { child?.kill?.(); } catch {}
    try { child?.unref?.(); } catch {}
    return Promise.resolve({ ok: false, reason: "spawn_error", elapsedMs: elapsed(), timeoutMs, exitCode: null, signal: null, stdoutBytes: 0 });
  }
  return new Promise((resolve) => {
    let settled = false;
    let abortReason = null;
    let stdoutBytes = 0;
    const chunks = [];
    let killGraceTimer = null;

    const finish = (result) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      clearTimeout(killGraceTimer);
      child.stdout?.off?.("data", onData);
      child.off?.("close", onClose);
      resolve(result);
    };

    const abort = (reason) => {
      if (abortReason !== null || settled) return;
      abortReason = reason;
      chunks.length = 0;
      try { child.stdout?.destroy?.(); } catch {}
      try { child.kill?.(); } catch {}
      if (settled) return;
      killGraceTimer = setTimeout(() => {
        try { child.unref?.(); } catch {}
        finish({ ok: false, reason: abortReason, elapsedMs: elapsed(), timeoutMs, exitCode: null, signal: null, stdoutBytes });
      }, PROBE_KILL_GRACE_MS);
    };

    const onData = (chunk) => {
      if (settled || abortReason !== null) return;
      const buffer = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
      stdoutBytes += buffer.length;
      if (stdoutBytes > maxOutputBytes) {
        abort("overflow");
        return;
      }
      chunks.push(buffer);
    };

    const onClose = (code, signal) => {
      if (abortReason !== null) {
        finish({ ok: false, reason: abortReason, elapsedMs: elapsed(), timeoutMs, exitCode: code ?? null, signal: signal ?? null, stdoutBytes });
        return;
      }
      if (signal != null) {
        finish({ ok: false, reason: "signal", elapsedMs: elapsed(), timeoutMs, exitCode: code ?? null, signal, stdoutBytes });
        return;
      }
      if (code !== 0) {
        finish({ ok: false, reason: "nonzero_exit", elapsedMs: elapsed(), timeoutMs, exitCode: code ?? null, signal: null, stdoutBytes });
        return;
      }
      finish({ ok: true, stdout: Buffer.concat(chunks, stdoutBytes).toString("utf8"), elapsedMs: elapsed(), timeoutMs, exitCode: 0, signal: null, stdoutBytes });
    };

    // 保留常驻 error 监听而不移除，避免提前结算后迟到的底层 error 触发 ERR_UNHANDLED_ERROR；
    // 结算前发生的 stdout error 必须判本次探测失败，且中止后 child.kill() 抛出的 error 不得覆盖原始 timeout/overflow 原因
    child.stdout.on("error", () => {
      if (settled || abortReason !== null) return;
      abort("stdout_error");
    });
    child.on("error", (error) => {
      if (settled) return;
      if (abortReason !== null) {
        try { child.unref?.(); } catch {}
        finish({ ok: false, reason: abortReason, elapsedMs: elapsed(), timeoutMs, exitCode: null, signal: null, stdoutBytes, error });
        return;
      }
      try { child.stdout?.destroy?.(); } catch {}
      finish({ ok: false, reason: "spawn_error", elapsedMs: elapsed(), timeoutMs, exitCode: null, signal: null, stdoutBytes, error });
    });
    child.stdout.on("data", onData);
    child.once("close", onClose);
    const timer = setTimeout(() => abort("timeout"), timeoutMs);
  });
}

async function readProcessIdentity(pid, options = {}) {
  if (!Number.isSafeInteger(pid) || pid <= 0) return null;
  if (pid === process.pid && cachedSelfIdentity !== null) return cachedSelfIdentity;
  let identity = null;
  if (process.platform === "linux") {
    try {
      const value = await readFile(`/proc/${pid}/stat`, "utf8");
      const fields = value.slice(value.lastIndexOf(") ") + 2).trim().split(/\s+/);
      identity = fields.length > 19 ? `linux:${fields[19]}` : null;
    } catch { identity = null; }
  } else if (process.platform === "darwin") {
    // 绝对路径 + 固定 LC_ALL=C / TZ=UTC + 独立前缀 darwin-utc:：
    // 既不受精简 PATH 与 locale/时区差异影响，也与旧版写本地时区的 darwin: 区分开，防止升级过渡期误抢活锁
    const timeoutMs = options.timeoutMs ?? DARWIN_PS_TIMEOUT_MS;
    const result = await runProcessProbe(
      "/bin/ps",
      ["-o", "lstart=", "-p", String(pid)],
      { timeoutMs, env: { ...process.env, LC_ALL: "C", TZ: "UTC" } },
    );
    const started = result.ok ? result.stdout.trim() : "";
    identity = started ? `darwin-utc:${started}` : null;
  }
  if (pid === process.pid && identity !== null) cachedSelfIdentity = identity;
  return identity;
}

// 两个时刻都是各自那一刻取的墙钟、之后固定不变，所以时钟回拨不影响比较。物理误差是非对称的：
// 同一进程下，内核建进程（startedAtMs）早于 Node 初始化完成取 performance.timeOrigin（recordedStartMs），
// Windows 高负载/杀软扫描时启动延迟可达十余秒（容差 30s）；而 PID 被新进程复用时新进程启动更晚（容差仅留 5s）。
const WINDOWS_BOOT_LAG_TOLERANCE_MS = 30_000;
const WINDOWS_CLOCK_SKEW_TOLERANCE_MS = 5_000;

export function windowsOwnerVerdict(startedAtMs, recordedStartMs) {
  if (!Number.isFinite(startedAtMs) || !Number.isFinite(recordedStartMs)) return null;
  const delta = startedAtMs - recordedStartMs;
  return delta >= -WINDOWS_BOOT_LAG_TOLERANCE_MS && delta <= WINDOWS_CLOCK_SKEW_TOLERANCE_MS ? "holder" : "reused";
}

function parseWindowsIsoTimestamp(raw) {
  if (typeof raw !== "string") return null;
  const trimmed = raw.replace(/^\uFEFF/, "").trim();
  const match = trimmed.match(WINDOWS_ISO_UTC);
  if (!match) return null;
  const [, year, month, day, hour, minute, second, frac = ""] = match;
  const millis = frac.slice(0, 3).padEnd(3, "0");
  const normalized = `${year}-${month}-${day}T${hour}:${minute}:${second}.${millis}Z`;
  const parsed = Date.parse(normalized);
  if (!Number.isFinite(parsed)) return null;
  return new Date(parsed).toISOString() === normalized ? parsed : null;
}

async function readLegacyDarwinProcessIdentity(pid, options = {}) {
  if (process.platform !== "darwin" || !Number.isSafeInteger(pid) || pid <= 0) return null;
  if (pid === process.pid && cachedSelfLegacyDarwinIdentity !== null) return cachedSelfLegacyDarwinIdentity;
  const timeoutMs = options.timeoutMs ?? DARWIN_PS_TIMEOUT_MS;
  const result = await runProcessProbe("/bin/ps", ["-o", "lstart=", "-p", String(pid)], { timeoutMs });
  const started = result.ok ? result.stdout.trim() : "";
  const identity = started ? `darwin:${started}` : null;
  if (pid === process.pid && identity !== null) cachedSelfLegacyDarwinIdentity = identity;
  return identity;
}

function resolveWindowsSystemRoot(options, env) {
  for (const candidate of [options.systemRoot, env?.SystemRoot, env?.SYSTEMROOT, env?.windir]) {
    if (typeof candidate !== "string") continue;
    const trimmed = candidate.trim();
    // 要求带盘符的完全限定根路径（如 C:\Windows），拒绝 \Windows、/Windows 等相对当前盘符的路径和 UNC 路径
    if (trimmed && WINDOWS_DRIVE_ROOT.test(trimmed)) return trimmed;
  }
  return "C:\\Windows";
}

export async function readWindowsProcessStart(pid, options = {}) {
  const platform = options.platform ?? process.platform;
  if (platform !== "win32" || !Number.isSafeInteger(pid) || pid <= 0 || pid > WINDOWS_MAX_PID) return null;
  const timeoutMs = options.timeoutMs ?? WINDOWS_PROCESS_START_TIMEOUT_MS;
  if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
    options.onFailure?.({ reason: "budget_exhausted", elapsedMs: 0, timeoutMs, exitCode: null, signal: null, stdoutBytes: 0 });
    return null;
  }
  const env = options.env ?? process.env;
  const maxOutputBytes = options.maxOutputBytes ?? PROBE_MAX_OUTPUT_BYTES;
  const spawnImpl = options.spawn ?? spawn;
  const systemRoot = resolveWindowsSystemRoot(options, env);
  // 按系统目录里的绝对路径起：宿主给 hook 的 PATH 不一定带 System32，也不让 PATH 上同名的别的程序冒充
  const powershell = win32.join(systemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  const script = `$ErrorActionPreference = 'Stop'; [Diagnostics.Process]::GetProcessById(${pid}).StartTime.ToUniversalTime().ToString('o', [Globalization.CultureInfo]::InvariantCulture)`;
  const result = await runProcessProbe(
    powershell,
    ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command", script],
    { timeoutMs, maxOutputBytes, windowsHide: true, spawnImpl, ...(options.env ? { env: options.env } : {}) },
  );
  if (!result.ok) {
    options.onFailure?.(result);
    return null;
  }
  const started = parseWindowsIsoTimestamp(result.stdout);
  if (started === null) {
    options.onFailure?.({ ...result, ok: false, reason: "invalid_output" });
    return null;
  }
  return started;
}

async function verifyLockOwnership(target, ownerToken, lockIo) {
  return (await verifyOwnerTokenStillCurrent(target, ownerToken, lockIo)) === "owned";
}

async function releaseOwnedLock(target, ownerToken, lockIo) {
  const quarantine = `${target.lock}.released-${ownerToken}`;
  // 放锁只能自己做：首次与每次 Windows 瞬态重试前都以双 stat 夹住 readFile 复核 ownerToken 仍属于自己，避免误删接替者的锁
  const verifyOnRename = () => verifyLockOwnership(target, ownerToken, lockIo);
  try {
    const renamed = await renameWithWindowsRetry(target.lock, quarantine, lockIo, verifyOnRename);
    if (!renamed) return;
  } catch (error) {
    if (error?.code === "ENOENT") return;
    throw error;
  }
  await removeQuarantine(quarantine, lockIo);
}
