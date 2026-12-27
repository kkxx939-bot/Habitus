// GENERATED FROM plugins/memory-plugin-shared/lib. DO NOT EDIT.
import { randomUUID } from "node:crypto";
import { requireHostAdapter } from "./host-adapter.mjs";
import {
  acknowledgeOutboxItem,
  bindOutboxItem,
  blockOutboxItem,
  claimIsActive,
  claimOutboxItem,
  enqueueDelta,
  listOutbox,
  listPendingSessions,
  releaseOutboxItem,
} from "./outbox.mjs";
import {
  DEFAULT_MAX_REQUEST_BYTES,
  REMEMBER_PARTS_FEATURE,
  REMINDERS_FEATURE,
  WORKSPACE_SCOPE_FEATURE,
  hasFeature,
  maxRequestBytes,
  requireCompatibleService,
} from "./compat.mjs";
import { HabitusServiceClient, errorText, rememberBody } from "./service-client.mjs";
import { INVALID_CAPTURE_CWD, condenseRecallQuery, executeRecallWorkspace, normalizeStrictCwd } from "./recall-workspace.mjs";
export { condenseRecallQuery };
import { requireInjectionReceipt } from "./injection-receipt.mjs";
import { stripMedia } from "./media.mjs";
import { sendRememberParts, splitRememberBody } from "./remember-parts.mjs";
import { replaceJsonDurably } from "./atomic-file.mjs";
import { writeOperationLog } from "./operation-log.mjs";
import { mkdir, readFile, rm, stat } from "node:fs/promises";
import { join, relative, isAbsolute } from "node:path";
import {
  listStateSessions,
  readState,
  removeState,
  stateModifiedAt,
  withSessionLock,
  writeState,
} from "./state-store.mjs";

const CLAIMED_REMINDERS_KEPT = 64;
// 注入回执在消费推进之后留最近这么多条（兼顾转写重写/重读）；还没被采集游标越过的未消费回执（pendingInjectionNonces）
// 以及读转写失败（captureFailure）期间的回执一条不丢，游标推进且读成之后再收回到这么多条
export const INJECTION_RECEIPTS_KEPT = 256;
// 原样超过读取额度、跳过没读的转写行（jsonl.mjs）：会话状态里留最近这么多条给 doctor 列
const SKIPPED_LINES_KEPT = 16;
// 服务上次给出的请求体上限：入队时（Stop 的前台，不问服务）按它把一段增量在轮的边界拆成几批
const SERVICE_LIMITS_FILE = "service-limits.json";
const MiB = 1024 * 1024;

function utcDate() { return new Date().toISOString().slice(0, 10); }

async function pathExists(path) {
  try { await stat(path); return true; }
  catch (error) { if (error?.code === "ENOENT") return false; throw error; }
}

async function knownRequestLimit(stateRoot) {
  try {
    const value = JSON.parse(await readFile(join(stateRoot, SERVICE_LIMITS_FILE), "utf8"));
    return Number.isSafeInteger(value?.maxRequestBytes) && value.maxRequestBytes > 0 ? value.maxRequestBytes : DEFAULT_MAX_REQUEST_BYTES;
  } catch {
    return DEFAULT_MAX_REQUEST_BYTES;
  }
}

async function recordRequestLimit(stateRoot, limit) {
  if (await knownRequestLimit(stateRoot) === limit) return;
  await mkdir(stateRoot, { recursive: true, mode: 0o700 });
  await replaceJsonDurably(join(stateRoot, SERVICE_LIMITS_FILE), { schemaVersion: 1, maxRequestBytes: limit });
}

function megabytes(bytes) {
  return `${(bytes / MiB).toFixed(1)} MiB`;
}

// 把这一段增量的各轮按请求体上限贪心拼成几批：一轮绝不拆开（裁定 69），每批都以一轮结束收尾；
// 单独一轮就超限的自成一批，送的时候把这一批的请求体分块上传（remember-parts.mjs）
function groupTurns(turns, envelopeBytes, limit) {
  const groups = [];
  let current = null;
  for (const turn of turns) {
    const sizes = turn.records.map((record) => Buffer.byteLength(JSON.stringify(record)));
    const turnBytes = sizes.reduce((sum, size) => sum + size, 0) + Math.max(0, sizes.length - 1);
    const separator = current != null && current.records.length > 0 && sizes.length > 0 ? 1 : 0;
    if (current != null && current.records.length > 0 && sizes.length > 0 && current.bytes + separator + turnBytes > limit) {
      groups.push(current);
      current = null;
    }
    if (current == null) current = { records: [], bytes: envelopeBytes, nextCursor: null };
    if (sizes.length > 0) current.bytes += (current.records.length > 0 ? 1 : 0) + turnBytes;
    current.records.push(...turn.records);
    current.nextCursor = turn.nextCursor;
  }
  if (current != null) groups.push(current);
  return groups;
}

// 送一批时要的本地服务口径：请求体上限、分块上传能力与 workspace_scope_v1 能力
function deliveryLimits(capabilities) {
  return {
    limit: maxRequestBytes(capabilities),
    parts: hasFeature(capabilities, REMEMBER_PARTS_FEATURE),
    workspaceScope: hasFeature(capabilities, WORKSPACE_SCOPE_FEATURE),
  };
}

function resolveInputCwd(adapter, input) {
  const raw = typeof adapter.cwd === "function" ? adapter.cwd(input) : input?.cwd;
  return normalizeStrictCwd(raw);
}

// 采集写库用 cwd：有效则原样送出；宿主显式给了非法目录（空串/空白/控制字符或 cwdInvalid）则送 "unknown"，
// 确保服务端记 EXPLICIT_UNSCOPED 而不是当成缺省静默继承旧仓；真正未提供目录时返回 null 保留正常继承
function resolveCaptureCwd(adapter, input) {
  const valid = resolveInputCwd(adapter, input);
  if (valid) return valid;
  if (input != null && ((input.cwd !== undefined && input.cwd !== null) || input.cwdInvalid === true)) {
    return INVALID_CAPTURE_CWD;
  }
  return null;
}

function receiptKey(item) {
  return item.nonce || item.digest;
}

// 裁剪注入回执：读转写失败期间一条不丢；平时保留所有还没被采集游标消费的回执（pendingNonces），
// 已经被消费的回执按时间顺序保留最近 INJECTION_RECEIPTS_KEPT 条，避免连续未完结轮次或重读导致旧回执被挤掉
function pruneReceipts(receipts, pendingNonces, captureFailure) {
  if (captureFailure != null || receipts.length <= INJECTION_RECEIPTS_KEPT) return receipts;
  const pending = new Set(pendingNonces);
  let consumedKept = 0;
  const kept = [];
  for (let index = receipts.length - 1; index >= 0; index -= 1) {
    const item = receipts[index];
    if (item.nonce != null && pending.has(item.nonce)) {
      kept.push(item);
      continue;
    }
    if (consumedKept < INJECTION_RECEIPTS_KEPT) {
      kept.push(item);
      consumedKept += 1;
    }
  }
  return kept.reverse();
}

// 会话状态的注入回执里加一条：按 nonce（老回执只有 digest）去重，并标成"待采集游标消费"
function appendReceiptState(state, receipt) {
  const unique = new Map(state.injectionReceipts.map((item) => [receiptKey(item), item]));
  unique.set(receipt.nonce, receipt);
  const pendingNonces = [...new Set([...(state.pendingInjectionNonces || []), receipt.nonce])];
  return {
    injectionReceipts: pruneReceipts([...unique.values()], pendingNonces, state.captureFailure),
    pendingInjectionNonces: pendingNonces,
  };
}

const ISO_TIMESTAMP = /^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})$/i;

// 保留微秒精度比较提醒的 claimed_at：既把同一时刻的不同时区写法（Z / +08:00）认成同一次领取，
// 又不会像 Date.parse 那样把毫秒内的新租约截断成同一个时刻
function parseTimestampMicros(value) {
  if (typeof value !== "string") return null;
  const match = value.trim().match(ISO_TIMESTAMP);
  if (!match) return null;
  const zone = match[3].length === 5 ? `${match[3].slice(0, 3)}:${match[3].slice(3)}` : match[3];
  const baseMs = Date.parse(`${match[1]}${zone}`);
  if (!Number.isFinite(baseMs)) return null;
  const micros = (match[2] || "").slice(0, 6).padEnd(6, "0");
  return BigInt(baseMs) * 1000n + BigInt(micros);
}

// 一条提醒的去重键：同一会话在租约内重取会拿回同一条（claimed_at 不变），租约过期重领时服务端签发新的 claimed_at
function reminderKey(item) {
  return JSON.stringify([item.request_id, item.claimed_at]);
}

// 这一批里会话状态还没记过的提醒（租约内同 claimed_at 不再注入；过期重领带更新 claimed_at 照常注入；
// 并发晚到的更早 claimed_at 不倒灌；同批重复 request_id 只留最新一条，免得 agent 同一轮重复问）
function unclaimedReminders(state, usable) {
  const seen = new Set();
  const latestMicros = new Map();
  for (const item of state.remindersClaimed || []) {
    seen.add(reminderKey(item));
    const micros = parseTimestampMicros(item.claimed_at);
    if (micros != null) {
      const prev = latestMicros.get(item.request_id);
      if (prev == null || micros > prev) latestMicros.set(item.request_id, micros);
    }
  }
  // 同批里若同一 request_id 出现多次，保留 claimed_at 最新的那一条（保持首次出现的位置顺序）
  const dedupedBatch = [];
  const batchIndex = new Map();
  for (const item of usable) {
    const existingAt = batchIndex.get(item.request_id);
    if (existingAt == null) {
      batchIndex.set(item.request_id, dedupedBatch.length);
      dedupedBatch.push(item);
      continue;
    }
    const prevMicros = parseTimestampMicros(dedupedBatch[existingAt].claimed_at);
    const nextMicros = parseTimestampMicros(item.claimed_at);
    if (prevMicros != null && nextMicros != null && nextMicros > prevMicros) {
      dedupedBatch[existingAt] = item;
    }
  }
  const fresh = [];
  for (const item of dedupedBatch) {
    const key = reminderKey(item);
    if (seen.has(key)) continue;
    const micros = parseTimestampMicros(item.claimed_at);
    const prevMicros = latestMicros.get(item.request_id);
    if (micros != null && prevMicros != null && micros <= prevMicros) continue;
    seen.add(key);
    if (micros != null) latestMicros.set(item.request_id, micros);
    fresh.push(item);
  }
  return fresh;
}

function appendClaimed(state, fresh) {
  // 同一 request_id 过期重领出新 claimed_at 时替换掉它更旧的 ISO 记录，避免反复续领挤占 64 条去重窗口
  const superseded = new Map();
  for (const item of fresh) {
    const micros = parseTimestampMicros(item.claimed_at);
    if (micros != null) {
      const prev = superseded.get(item.request_id);
      if (prev == null || micros > prev) superseded.set(item.request_id, micros);
    }
  }
  const kept = (state.remindersClaimed || []).filter((item) => {
    const newer = superseded.get(item.request_id);
    if (newer == null) return true;
    const current = parseTimestampMicros(item.claimed_at);
    return current == null || current > newer;
  });
  return [
    ...kept,
    ...fresh.map((item) => ({ request_id: item.request_id, claimed_at: item.claimed_at })),
  ].slice(-CLAIMED_REMINDERS_KEPT);
}

function occurredAt(input) {
  const candidate = input?.timestamp || input?.occurred_at;
  const parsed = candidate == null ? new Date() : new Date(candidate);
  return Number.isNaN(parsed.getTime()) ? new Date().toISOString() : parsed.toISOString();
}

// 召回 / 取提醒没成（不抛异常的那些）：原因记进这一轮的 failures，返回"什么都没有"（召回给空串、取提醒给空清单）。
// retryable 是服务回的那个（请求被拒、不可重试的照记成不可重试），没有服务回话的那几种（连不上、不兼容、预算用完）算可重试
function failed(turn, stage, reason, detail, nothing, retryable = true) {
  turn?.failures?.push({ stage, reason, detail: errorText(detail), retryable });
  return nothing;
}

// 一个请求没成的原因：连不上、超时（status 0）与回了非 2xx 分开记，一个是服务没起或不回话，一个是起了但出错
function requestFailure(response) {
  return response.status ? "request_failed" : "service_unavailable";
}

function failureDetail(response) {
  return response.status ? `HTTP ${response.status}: ${errorText(response.error)}` : errorText(response.error);
}

function mergeCarriedContext(existing, incoming) {
  const merged = Array.isArray(existing) ? [...existing] : [];
  for (const record of Array.isArray(incoming) ? incoming : []) {
    if (!record || typeof record !== "object") continue;
    if (record.type === "session" || record.type === "session_meta") {
      if (!merged.some((item) => item?.type === record.type)) merged.unshift(record);
    } else if (record.type === "turn_context") {
      const idx = merged.findIndex((item) => item?.type === "turn_context");
      if (idx >= 0) merged[idx] = record;
      else merged.push(record);
    } else {
      merged.push(record);
    }
  }
  return merged;
}

function readCarriedContext(state, cursor) {
  const entry = state?.carriedContext;
  if (!entry || typeof entry !== "object") return { records: [], anchor: null };
  if (!cursor || entry.fileIdentity !== cursor.fileIdentity || entry.generation !== cursor.generation) {
    return { records: [], anchor: null };
  }
  return {
    records: Array.isArray(entry.records) ? entry.records : [],
    anchor: entry.anchor && typeof entry.anchor === "object" ? entry.anchor : null,
  };
}

function withCarriedContext(current, cursor, carried, anchor = null) {
  const { carriedContextRecords: _legacy, carriedContext: _old, ...rest } = current;
  if ((carried.length > 0 || anchor != null) && cursor) {
    return {
      ...rest,
      carriedContext: {
        fileIdentity: cursor.fileIdentity,
        generation: cursor.generation,
        records: carried,
        ...(anchor != null ? { anchor } : {}),
      },
    };
  }
  return rest;
}

const CODEX_HOST_CONTEXT_PREFIXES = [
  "<environment_context",
  "<external_codex",
  "<recommended_plugins",
  "<user_instructions",
  "<skill>",
  "<in-app-browser",
  "<turn_aborted",
  "<user_shell_command",
  "# AGENTS.md instructions",
];

function codexMessageText(content) {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((block) => (typeof block === "string" ? block : typeof block?.text === "string" ? block.text : ""))
    .filter(Boolean)
    .join("\n");
}

const CODEX_PERSISTABLE_ITEM_TYPES = new Set([
  "message",
  "agent_message",
  "sub_agent_activity",
  "function_call",
  "custom_tool_call",
  "tool_search_call",
  "function_call_output",
  "custom_tool_call_output",
  "tool_search_output",
]);

function isNonPersistableCodexPreamble(record) {
  if (!record || typeof record !== "object") return true;
  if (record.type === "session" || record.type === "session_meta") return true;
  if (record.type === "event_msg") return record.payload?.type !== "sub_agent_activity";
  if (record.type !== "response_item") return false;
  const item = record.payload;
  if (!item || typeof item !== "object") return true;
  if (!CODEX_PERSISTABLE_ITEM_TYPES.has(item.type)) return true;
  if (item.type === "agent_message") {
    return !codexMessageText(item.content).trim();
  }
  if (item.type === "message") {
    const role = typeof item.role === "string" ? item.role.toLowerCase() : "";
    if (role !== "user" && role !== "assistant") return true;
    const text = codexMessageText(item.content).trimStart();
    if (role === "user") {
      return !text || CODEX_HOST_CONTEXT_PREFIXES.some((prefix) => text.startsWith(prefix));
    }
    return !text && item.phase !== "final_answer";
  }
  return false;
}

function hasLeadingTurnContext(records) {
  for (const record of records) {
    if (!record || typeof record !== "object") continue;
    if (record.type === "turn_context") {
      return record.payload != null && typeof record.payload === "object" && "cwd" in record.payload;
    }
    if (isNonPersistableCodexPreamble(record)) continue;
    return false;
  }
  return false;
}

export function filterCarriedContextForRecords(carried, records) {
  if (!Array.isArray(carried) || carried.length === 0) return [];
  const hasHeader = records.some((r) => r?.type === "session" || r?.type === "session_meta");
  const startsWithTurnContext = hasLeadingTurnContext(records);
  return carried.filter((r) => {
    if (hasHeader && (r?.type === "session" || r?.type === "session_meta")) return false;
    if (startsWithTurnContext && r?.type === "turn_context") return false;
    return true;
  });
}

const PARTS_HOOK_CONTEXT_PREFIX = /^\s*(?:UserPromptSubmit|SessionStart|Stop) hook additional context:/;

function isSpokenPartsUser(record, stripHookContextPrefix) {
  const info = record?.info;
  if (!info || info.role !== "user" || info.summary === true || info.mode === "compaction") return false;
  if (!Array.isArray(record.parts)) return false;
  return record.parts.some((p) => (
    p?.type === "text" && typeof p.text === "string" && Boolean(p.text.trim()) && !p.synthetic && !p.ignored
    && !(stripHookContextPrefix && PARTS_HOOK_CONTEXT_PREFIX.test(p.text))
  ));
}

function isSpokenClaudeUser(record) {
  if (!record || record.type !== "user" || record.isSidechain === true || record.isMeta === true) return false;
  if (record.isCompactSummary === true || record.message?.role !== "user") return false;
  const content = record.message.content;
  const allowed = (
    (record.origin && typeof record.origin === "object" && typeof record.origin.kind === "string")
    || record.turnOrigin === "sdk"
    || (() => {
      const first = typeof content === "string"
        ? content
        : Array.isArray(content)
          ? content.find((b) => b?.type === "text" && typeof b.text === "string")?.text
          : null;
      return typeof first === "string" && first.trimStart().startsWith("<bash-input>");
    })()
  );
  if (!allowed) return false;
  if (typeof content === "string") return Boolean(content.trim());
  return Array.isArray(content) && content.some((b) => b?.type === "text" && typeof b.text === "string" && Boolean(b.text.trim()));
}

function applyCarriedCwdAnchor(records, carriedAnchor) {
  if (!carriedAnchor || typeof carriedAnchor !== "object") return records;
  const { kind, anchor, stripHookContextPrefix = false } = carriedAnchor;
  if (!anchor || typeof anchor !== "object") return records;
  if (kind === "parts") {
    const hasOwn = records.some((r) => {
      const info = r?.info;
      if (!info || typeof info !== "object" || info.summary === true || info.mode === "compaction") return false;
      if (info.role !== "assistant" && !isSpokenPartsUser(r, stripHookContextPrefix)) return false;
      const p = info.path;
      return (p && typeof p === "object" && (Object.prototype.hasOwnProperty.call(p, "root") || Object.prototype.hasOwnProperty.call(p, "cwd")))
        || Object.prototype.hasOwnProperty.call(info, "cwd");
    });
    if (hasOwn) return records;
    let userIdx = records.findIndex((r) => isSpokenPartsUser(r, stripHookContextPrefix));
    if (userIdx < 0) userIdx = records.findIndex((r) => r?.info?.role === "user");
    if (userIdx < 0) return records;
    return records.map((r, idx) => (idx === userIdx ? { ...r, info: { ...r.info, ...anchor } } : r));
  }
  if (kind === "claude") {
    const hasOwn = records.some((r) => (
      r && typeof r === "object" && Object.prototype.hasOwnProperty.call(r, "cwd")
      && ((r.type === "assistant" && r.isSidechain !== true && r.isMeta !== true) || isSpokenClaudeUser(r))
    ));
    if (hasOwn) return records;
    let userIdx = records.findIndex(isSpokenClaudeUser);
    if (userIdx < 0) userIdx = records.findIndex((r) => r?.type === "user" && r?.message?.role === "user");
    if (userIdx < 0) return records;
    return records.map((r, idx) => (idx === userIdx ? { ...r, cwd: anchor.cwd } : r));
  }
  return records;
}

function prependCarriedToFirstNonEmptyTurn(turns, carried, carriedAnchor = null) {
  if (!carried.length && carriedAnchor == null) return { turns, applied: false };
  const firstIdx = turns.findIndex((turn) => turn.records.length > 0);
  if (firstIdx < 0) return { turns, applied: false };
  const target = turns[firstIdx];
  const prefix = filterCarriedContextForRecords(carried, target.records);
  const anchored = applyCarriedCwdAnchor(target.records, carriedAnchor);
  if (!prefix.length && anchored === target.records) return { turns, applied: true };
  const updated = turns.map((turn, idx) => (idx === firstIdx ? { ...turn, records: [...prefix, ...anchored] } : turn));
  return { turns: updated, applied: true };
}

export class PluginCore {
  constructor(config, { service } = {}) {
    this.config = config;
    this.service = service || new HabitusServiceClient(config);
  }

  async sessionStart(adapterValue, input) {
    const adapter = requireHostAdapter(adapterValue);
    const compatibility = await this.#compatible(adapter);
    if (!compatibility.ok) throw new Error(`Habitus service unavailable: ${compatibility.error || "capabilities failed"}`);
    return this.#locked(adapter, input, (state) => state);
  }

  async recoverPending(adapterValue, input) {
    const adapter = requireHostAdapter(adapterValue);
    const compatibility = await this.#compatible(adapter);
    if (!compatibility.ok) return { retryable: true, reason: "service_incompatible", error: compatibility.error };
    const limits = deliveryLimits(compatibility.capabilities);
    const current = adapter.nativeSessionId(input);
    const pending = await listPendingSessions(this.config.stateRoot, adapter.host);
    const sessions = [current, ...pending.filter((value) => value !== current)];
    const results = [];
    for (const nativeSessionId of sessions) results.push(await this.#drainSession(adapter, nativeSessionId, limits));
    return { current: results[0], recoveredSessions: sessions.length };
  }

  async enqueueCapture(adapterValue, input) {
    const adapter = requireHostAdapter(adapterValue);
    const limit = await knownRequestLimit(this.config.stateRoot);
    return this.#locked(adapter, input, async (state) => {
      const queued = await listOutbox(this.config.stateRoot, adapter.host, state.nativeSessionId);
      let hasPendingOutbox = queued.length > 0;
      let captureCursor = hasPendingOutbox ? queued.at(-1).transcriptEndCursor : state.acknowledgedTranscriptCursor;
      let current = state;
      let enqueued = false;
      let advanced = false;
      let inLoopCarried = [];
      let inLoopAnchor = null;
      let inLoopStream = null;
      // 一次只读一段（maxTranscriptBytes），读到文件末尾为止；每段读完就落进 outbox，中途被杀下次从最后一批的结束处接着读
      while (true) {
        let delta;
        try {
          delta = await adapter.readTranscriptDelta(input, captureCursor, this.config, current.injectionReceipts);
        } catch (error) {
          // 读不出来（比如剥完媒体一轮仍超读取额度）每次 Stop 都会照样失败：记在会话状态里，doctor 列出来（错误照常往上抛、进操作日志）。
          // since 是这一串失败的第一次（从那以后没读成过），at 是最近一次
          const at = new Date().toISOString();
          const since = current.captureFailure?.since ?? current.captureFailure?.at ?? at;
          const captureFailure = { reason: String(error?.message || error).slice(0, 512), since, at };
          await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, { ...current, captureFailure }).catch(() => {});
          throw error;
        }
        if (delta == null) break;
        // 媒体载荷在入队前换成占位（media.mjs）：outbox 里与送出去的都不带它（readJsonlDelta 读的时候已剥过，这里对哪种适配器都兜住）
        const rawTurns = (delta.turns ?? [{ records: delta.records, nextCursor: delta.nextCursor }])
          .map((turn) => ({ records: turn.records.map(stripMedia), nextCursor: turn.nextCursor }));
        const streamMatches = (
          inLoopStream != null
          && inLoopStream.fileIdentity === delta.nextCursor.fileIdentity
          && inLoopStream.generation === delta.nextCursor.generation
        );
        const storedCarried = readCarriedContext(current, delta.nextCursor);
        const prevCarried = mergeCarriedContext(storedCarried.records, streamMatches ? inLoopCarried : []);
        const prevAnchor = (streamMatches && inLoopAnchor != null) ? inLoopAnchor : storedCarried.anchor;
        const deltaCarried = Array.isArray(delta.carryRecords) ? delta.carryRecords : [];
        const deltaAnchor = delta.carryCwdAnchor && typeof delta.carryCwdAnchor === "object" ? delta.carryCwdAnchor : null;
        if (rawTurns.every((turn) => turn.records.length === 0)) {
          if (!hasPendingOutbox) {
            advanced = true;
            const nextCarried = mergeCarriedContext(prevCarried, deltaCarried);
            const nextAnchor = deltaAnchor ?? prevAnchor;
            current = withCarriedContext({ ...current, acknowledgedTranscriptCursor: delta.nextCursor }, delta.nextCursor, nextCarried, nextAnchor);
            await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, current);
            inLoopCarried = [];
            inLoopAnchor = null;
            inLoopStream = null;
          } else {
            // outbox 尚有未确认批次时绝不抢跑推进 acknowledgedTranscriptCursor，仅在本次循环内暂存上下文以便同轮后续分块拼接；
            // 若本次再无非空轮次，等 outbox 落定后下次会从队尾游标顺序重读，避免游标回退与重复插入 turn_context
            inLoopCarried = mergeCarriedContext(streamMatches ? inLoopCarried : [], deltaCarried);
            inLoopAnchor = deltaAnchor ?? (streamMatches ? inLoopAnchor : null);
            inLoopStream = { fileIdentity: delta.nextCursor.fileIdentity, generation: delta.nextCursor.generation };
          }
        } else {
          advanced = true;
          const { turns } = prependCarriedToFirstNonEmptyTurn(rawTurns, prevCarried, prevAnchor);
          await this.#enqueueTurns(adapter, current, input, delta, turns, limit);
          enqueued = true;
          hasPendingOutbox = true;
          inLoopCarried = [];
          inLoopAnchor = null;
          inLoopStream = null;
          const nextCarried = mergeCarriedContext([], deltaCarried);
          if (current.carriedContext != null || current.carriedContextRecords != null || nextCarried.length > 0 || deltaAnchor != null) {
            current = withCarriedContext(current, delta.nextCursor, nextCarried, deltaAnchor);
            await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, current);
          }
        }
        // 这一段已经落下（游标越过了这几行）之后再记：落下之前失败的话，下一次重读还会再碰到它们
        if (advanced && delta.skippedLines?.length > 0) current = await this.#recordSkippedLines(adapter, input, current, delta.skippedLines);
        captureCursor = delta.nextCursor;
        if (delta.more !== true) break;
      }
      // 游标真正前进了，说明这一段里待消费的注入回执都已过剥离关；清空待消费标记并收回到常驻窗口（未前进时原样保留）
      if (advanced && (current.captureFailure != null || current.pendingInjectionNonces != null || current.injectionReceipts.length > INJECTION_RECEIPTS_KEPT)) {
        const { captureFailure: _resolved, pendingInjectionNonces: _consumed, ...rest } = current;
        current = { ...rest, injectionReceipts: current.injectionReceipts.slice(-INJECTION_RECEIPTS_KEPT) };
        await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, current);
      } else if (current.captureFailure != null) {
        const { captureFailure: _resolved, ...rest } = current;
        current = {
          ...rest,
          injectionReceipts: pruneReceipts(current.injectionReceipts, current.pendingInjectionNonces || [], null),
        };
        await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, current);
      }
      return { state: current, enqueued };
    });
  }

  // 游标越过的、原样超过读取额度没读的转写行：每行记一条操作日志，会话状态里留最近几条（doctor 列出来），采集照常往下走。
  // 游标没越过的不在这里（jsonl.mjs 只报越过了的），同一行不会记两次
  async #recordSkippedLines(adapter, input, state, lines) {
    const at = new Date().toISOString();
    for (const line of lines) {
      await writeOperationLog(this.config, adapter, input, {
        hook: "capture",
        stage: "read_transcript",
        status: "skipped",
        retryable: false,
        reason: "line_exceeds_read_limit",
        error: new Error(`transcript line ${line.lineCount} (${line.bytes} bytes) exceeds the ${this.config.maxTranscriptBytes}-byte read limit and was skipped`),
      });
    }
    const skipped = [...(state.skippedTranscriptLines ?? []), ...lines.map((line) => ({ ...line, at }))].slice(-SKIPPED_LINES_KEPT);
    const next = { ...state, skippedTranscriptLines: skipped };
    await writeState(this.config.stateRoot, adapter.host, next.nativeSessionId, next);
    return next;
  }

  async #enqueueTurns(adapter, state, input, delta, turns, limit) {
    const at = occurredAt(input);
    const cwd = resolveCaptureCwd(adapter, input);
    const draft = {
      host: adapter.host,
      nativeSessionId: state.nativeSessionId,
      conversationId: state.conversationId,
      startedOn: state.startedOn,
      protocol: adapter.protocol,
      occurredAt: at,
      ...(cwd ? { cwd } : {}),
    };
    // 请求体除去 records 的部分按最长的写法量（序号取最大、after_turn 取 false），拼出来的每批都不会少算
    const envelopeBytes = Buffer.byteLength(rememberBody({
      ...draft, deliveryId: "0".repeat(64), payload: { records: [] }, startSequence: Number.MAX_SAFE_INTEGER, afterTurn: false,
    }));
    const groups = groupTurns(turns, envelopeBytes, limit);
    let startCursor = delta.startCursor;
    for (const [index, group] of groups.entries()) {
      await enqueueDelta(this.config.stateRoot, {
        ...draft,
        payload: { records: group.records },
        afterTurn: index === groups.length - 1 ? delta.afterTurn : true,
        transcriptStartCursor: startCursor,
        transcriptEndCursor: group.nextCursor,
        createdAt: new Date().toISOString(),
      });
      startCursor = group.nextCursor;
    }
  }

  async drain(adapterValue, input) {
    const adapter = requireHostAdapter(adapterValue);
    const compatibility = await this.#compatible(adapter);
    if (!compatibility.ok) return { retryable: true, reason: "service_incompatible", error: compatibility.error };
    return this.#drainSession(adapter, adapter.nativeSessionId(input), deliveryLimits(compatibility.capabilities));
  }

  // 一次 UserPromptSubmit（召回 + 取提醒）共用的这一轮：capabilities 只问一次，所有请求落在同一个预算里（config.promptBudgetMs）。
  // 取提醒占预算的最后一段（reminderTimeoutMs，最多一半），召回这边（capabilities、ready、recall）用前面的部分。
  // failures 收这一轮召回 / 取提醒没成的原因（不是异常的那些：连不上、不兼容、未就绪、预算用完、非 2xx），调用方据此记操作日志
  beginPrompt() {
    const budgetMs = this.config.promptBudgetMs || 10_000;
    const reminderMs = Math.min(this.config.reminderTimeoutMs || 2_000, Math.floor(budgetMs / 2));
    const end = Date.now() + budgetMs;
    return { end, recallEnd: end - reminderMs, compatibility: null, failures: [] };
  }

  async recall(adapterValue, input, turn = null) {
    const adapter = requireHostAdapter(adapterValue);
    const prompt = adapter.prompt(input);
    if (!prompt || !prompt.trim()) return "";
    const strictScope = adapter.requireWorkspaceScope === true;
    const cwd = resolveInputCwd(adapter, input);
    if (strictScope && !cwd) return "";
    const compatibility = await this.#compatible(adapter, turn);
    if (!compatibility.ok) return failed(turn, "recall", compatibility.reason, compatibility.error, "");
    if (strictScope && !hasFeature(compatibility.capabilities, WORKSPACE_SCOPE_FEATURE)) {
      return failed(turn, "recall", "workspace_scope_unsupported", `service lacks ${WORKSPACE_SCOPE_FEATURE}`, "");
    }
    const readyTimeout = this.#remaining(turn?.recallEnd, this.config.timeoutMs);
    if (readyTimeout === 0) return failed(turn, "recall", "prompt_budget_exhausted", "no time left for ready", "");
    const ready = await this.service.ready(readyTimeout);
    if (!ready.ok) return failed(turn, "recall", requestFailure(ready), ready.error, "", ready.retryable !== false);
    // 只看召回所需的就绪（recall_ready）：记忆写入侧停住（Job 失败待处置、在等模型恢复）时已有的记忆照样召回
    if (ready.result?.recall_ready !== true) return failed(turn, "recall", "service_not_ready", `status ${ready.result?.status}`, "");
    const state = await this.#locked(adapter, input, (value) => value);
    const recallTimeout = this.#remaining(turn?.recallEnd, this.config.timeoutMs);
    if (recallTimeout === 0) return failed(turn, "recall", "prompt_budget_exhausted", "no time left for recall", "");
    const recallOpts = strictScope ? { cwd, failClosed: true, includeProfile: true } : {};
    const response = await this.service.recall(condenseRecallQuery(prompt), state, recallTimeout, recallOpts);
    if (!response.ok) return failed(turn, "recall", requestFailure(response), failureDetail(response), "", response.retryable !== false);
    if (strictScope && response.result?.safe_to_use !== true) {
      return failed(turn, "recall", "recall_unsafe", `outcome ${response.result?.outcome || "degraded"}`, "");
    }
    if (strictScope && response.result?.outcome && response.result.outcome !== "grounded") {
      return "";
    }
    return typeof response.result?.context === "string" ? response.result.context : "";
  }

  // 严格分仓按需召回（供 Pi 原生工具或带会话上下文的调用方）：委托共享 executeRecallWorkspace，
  // 缺 cwd / 缺能力 / 非 safe_to_use 均显式返回 degraded
  async recallWorkspace(adapterValue, input, { query, includeProfile = false, scopeMode = null, timeoutMs } = {}) {
    const adapter = requireHostAdapter(adapterValue);
    const normalizedQuery = condenseRecallQuery(typeof query === "string" ? query : "");
    if (!normalizedQuery) return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: "empty_query" };
    const cwd = resolveInputCwd(adapter, input);
    if (!cwd) return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: "missing_cwd" };
    const compatibility = await this.#compatible(adapter);
    if (!compatibility.ok) {
      return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: compatibility.reason || "service_unavailable", detail: errorText(compatibility.error) };
    }
    if (!hasFeature(compatibility.capabilities, WORKSPACE_SCOPE_FEATURE)) {
      return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: "workspace_scope_unsupported" };
    }
    const resolvedTimeout = timeoutMs || this.config.timeoutMs;
    const ready = await this.service.ready(resolvedTimeout);
    if (!ready.ok || ready.result?.recall_ready !== true) {
      return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: ready.ok ? "service_not_ready" : requestFailure(ready) };
    }
    const state = await this.#locked(adapter, input, (value) => value);
    const recallOpts = { cwd, failClosed: true, includeProfile };
    if (typeof scopeMode === "string" && scopeMode) recallOpts.scopeMode = scopeMode;
    const response = await this.service.recall(normalizedQuery, state, resolvedTimeout, recallOpts);
    if (!response.ok) {
      return { ok: false, outcome: "degraded", safeToUse: false, context: "", notes: [], reason: requestFailure(response), detail: failureDetail(response) };
    }
    const result = response.result || {};
    const safeToUse = result.safe_to_use === true;
    const outcome = typeof result.outcome === "string" ? result.outcome : (safeToUse ? (result.context ? "grounded" : "empty") : "degraded");
    const notes = Array.isArray(result.notes) ? result.notes : [];
    if (!safeToUse) {
      return { ok: false, outcome: "degraded", safeToUse: false, workspace: cwd, context: "", notes, reason: "recall_degraded" };
    }
    return { ok: true, outcome, safeToUse: true, workspace: cwd, context: typeof result.context === "string" ? result.context : "", notes };
  }

  // 无会话锁工作区召回直通口（供 MCP 等无宿主 session_id 场景）
  recallWorkspaceStateless({ query, cwd, includeProfile = false, scopeMode = "strict_workspace", timeoutMs } = {}) {
    return executeRecallWorkspace(
      this.config,
      { query, cwd, state: null, includeProfile, scopeMode, timeoutMs },
      { service: this.service },
    );
  }

  // 领取提醒并拼成注入块（没有就是空串）：拉取之后，去重、拼块、记下去重键与回执在同一次加锁里一次写盘（commitClaimedReminders）。
  // renderBlock(fresh) 给出 { injection, receipt }
  async claimReminderInjection(adapterValue, input, turn, renderBlock) {
    const adapter = requireHostAdapter(adapterValue);
    const usable = await this.#fetchReminders(adapter, input, turn);
    if (usable.length === 0) return "";
    const committed = await this.commitClaimedReminders(adapter, input, usable, renderBlock, turn);
    return committed?.injection ?? "";
  }

  // 在同一次加锁里：先核对等锁之后是否还有预算，再按会话状态里记下的去重键筛出没注入过的，交给 renderBlock 拼块，
  // 最后把去重键与回执一次写进会话状态。都注入过了或预算耗尽返回 null、不写盘；renderBlock 抛错时什么都不写、异常往上抛
  async commitClaimedReminders(adapterValue, input, usable, renderBlock, turn = null) {
    const adapter = requireHostAdapter(adapterValue);
    return this.#locked(adapter, input, async (current) => {
      if (turn?.end && this.#remaining(turn.end, this.config.reminderTimeoutMs) === 0) {
        return failed(turn, "claim_reminders", "prompt_budget_exhausted", "no time left for committing reminders", null);
      }
      const fresh = unclaimedReminders(current, usable);
      if (fresh.length === 0) return null;
      const block = await renderBlock(fresh);
      if (typeof block?.injection !== "string" || !block.injection) throw new Error("reminder injection is empty");
      const receipt = requireInjectionReceipt(block.receipt);
      if (turn?.end && this.#remaining(turn.end, this.config.reminderTimeoutMs) === 0) {
        return failed(turn, "claim_reminders", "prompt_budget_exhausted", "no time left for committing reminders", null);
      }
      const remindersClaimed = appendClaimed(current, fresh);
      const receipts = appendReceiptState(current, receipt);
      await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, { ...current, remindersClaimed, ...receipts });
      if (typeof adapter.onRemindersClaimed === "function") {
        try { await adapter.onRemindersClaimed(current.nativeSessionId, fresh, input); } catch {}
      }
      return { fresh, injection: block.injection, receipt };
    });
  }

  // 只领取、记下去重键，返回没注入过的提醒，不拼注入块也不记回执。要注入给 agent 的走 claimReminderInjection
  async claimReminders(adapterValue, input, turn = null) {
    const adapter = requireHostAdapter(adapterValue);
    const usable = await this.#fetchReminders(adapter, input, turn);
    if (usable.length === 0) return [];
    return this.#locked(adapter, input, async (current) => {
      if (turn?.end && this.#remaining(turn.end, this.config.reminderTimeoutMs) === 0) {
        return failed(turn, "claim_reminders", "prompt_budget_exhausted", "no time left for committing reminders", []);
      }
      const fresh = unclaimedReminders(current, usable);
      if (fresh.length === 0) return [];
      const remindersClaimed = appendClaimed(current, fresh);
      await writeState(this.config.stateRoot, adapter.host, current.nativeSessionId, { ...current, remindersClaimed });
      return fresh;
    });
  }

  // 向服务拉这一轮的提醒，返回形状可用的那些（还没去重）。只在 UserPromptSubmit 取（裁定 64 第 9 条）；
  // 失败、超时、服务没这个特性一律当这一轮没有提醒
  async #fetchReminders(adapter, input, turn) {
    if (!adapter.prompt(input)) return [];
    const compatibility = await this.#compatible(adapter, turn);
    if (!compatibility.ok) return failed(turn, "claim_reminders", compatibility.reason, compatibility.error, []);
    if (!hasFeature(compatibility.capabilities, REMINDERS_FEATURE)) return [];
    const exhausted = () => failed(turn, "claim_reminders", "prompt_budget_exhausted", "no time left for claiming reminders", []);
    if (this.#remaining(turn?.end, this.config.reminderTimeoutMs) === 0) return exhausted();
    const state = await this.#locked(adapter, input, (value) => value);
    // 等会话锁也花预算：拿到锁之后再量一次剩多少
    const timeoutMs = this.#remaining(turn?.end, this.config.reminderTimeoutMs);
    if (timeoutMs === 0) return exhausted();
    const response = await this.service.claimReminders({
      host: adapter.host,
      session: state.conversationId,
      at: new Date().toISOString(),
      limit: this.config.reminderClaimLimit || 3,
    }, timeoutMs);
    if (!response.ok) {
      return failed(turn, "claim_reminders", requestFailure(response), failureDetail(response), [], response.retryable !== false);
    }
    const reminders = Array.isArray(response.result?.reminders) ? response.result.reminders : [];
    return reminders.filter((item) => (
      item
      && typeof item.request_id === "string" && item.request_id.trim()
      && typeof item.text === "string" && item.text.trim()
      && typeof item.claimed_at === "string" && item.claimed_at.trim()
    ));
  }

  async recordInjection(adapterValue, input, receiptValue) {
    const adapter = requireHostAdapter(adapterValue);
    const receipt = requireInjectionReceipt(receiptValue);
    return this.#locked(adapter, input, async (state) => {
      const updated = { ...state, ...appendReceiptState(state, receipt) };
      await writeState(this.config.stateRoot, adapter.host, state.nativeSessionId, updated);
      return updated;
    });
  }

  async flush(adapterValue, input) {
    const adapter = requireHostAdapter(adapterValue);
    const drained = await this.drain(adapter, input);
    const state = await this.#locked(adapter, input, (value) => value);
    const remaining = await listOutbox(this.config.stateRoot, adapter.host, state.nativeSessionId);
    if (remaining.length > 0) return { ok: false, retryable: true, reason: "outbox_not_empty", drained };
    return this.service.flush(state);
  }

  // turn 是 beginPrompt 给的那一轮：同一轮里只问一次 capabilities，超时取预算剩下的；没有 turn（后台 worker）照常用 timeoutMs
  async #compatible(adapter, turn = null) {
    if (turn == null) return this.#negotiate(adapter);
    turn.compatibility ??= this.#negotiate(adapter, this.#remaining(turn.recallEnd, this.config.timeoutMs));
    return turn.compatibility;
  }

  async #negotiate(adapter, timeoutMs) {
    if (timeoutMs === 0) return { ok: false, retryable: true, reason: "prompt_budget_exhausted", error: "prompt budget exhausted" };
    const capabilities = await this.service.capabilities(timeoutMs);
    if (!capabilities.ok) return { ...capabilities, reason: requestFailure(capabilities) };
    try { requireCompatibleService(capabilities.result, adapter.protocol); }
    catch (error) { return { ok: false, retryable: true, reason: "service_incompatible", error: error?.message || String(error) }; }
    // 记下服务的请求体上限给入队用；记不下（盘满等）入队按默认上限拆，送的时候仍按服务这次给的核
    await recordRequestLimit(this.config.stateRoot, maxRequestBytes(capabilities.result)).catch(() => {});
    return { ok: true, capabilities: capabilities.result };
  }

  // 这一轮还剩多少毫秒给下一个请求（不超过它自己的超时）；没有截止时刻就用它自己的超时（undefined 走客户端默认）；用完了是 0
  #remaining(end, ceiling) {
    if (end == null) return ceiling;
    const left = end - Date.now();
    if (left <= 0) return 0;
    return ceiling ? Math.min(ceiling, left) : left;
  }

  async retireIdleSessions(adapterValue) {
    // 会话状态的退场（26 号清单 7.4）：宿主那边这个会话已经不在、该会话 outbox 为空、状态超过宽限期没动过，才删 state；
    // 锁目录在锁放掉时随之删掉，插件自己的转写镜像（状态目录 transcripts/ 下的）一并删掉。
    // "不在了"看宿主的原始数据：转写就是宿主文件的（Codex、Claude Code、pi）看那个文件；转写是插件镜像的（ZCode、DeepSeek Harness）
    // 由适配器的 sessionExists 去宿主的库 / 会话日志里查。老的状态没存 transcript 路径（或宿主会话 id）的不删（不知道它还在不在）。
    const adapter = requireHostAdapter(adapterValue);
    const retired = [];
    for (const nativeSessionId of await listStateSessions(this.config.stateRoot, adapter.host)) {
      try {
        const done = await withSessionLock(this.config.stateRoot, adapter.host, nativeSessionId, async () => {
          const state = await readState(this.config.stateRoot, adapter.host, nativeSessionId);
          if (!state?.transcriptPath) return false;
          if ((await listOutbox(this.config.stateRoot, adapter.host, nativeSessionId)).length > 0) return false;
          const modified = await stateModifiedAt(this.config.stateRoot, adapter.host, nativeSessionId);
          if (modified == null || Date.now() - modified < this.config.sessionRetireGraceMs) return false;
          if (!(await this.#hostSessionGone(adapter, state))) return false;
          await removeState(this.config.stateRoot, adapter.host, nativeSessionId);
          if (this.#isMirror(state.transcriptPath)) await rm(state.transcriptPath, { force: true });
          return true;
        });
        if (done) retired.push(nativeSessionId);
      } catch {
        // 某个会话的锁一时拿不到（正在用）或状态、宿主数据读不了：这次跳过，下次退场时再看
      }
    }
    return { retired };
  }

  async #hostSessionGone(adapter, state) {
    if (typeof adapter.sessionExists === "function") return !(await adapter.sessionExists(state));
    return !(await pathExists(state.transcriptPath));
  }

  // 插件自己写的转写镜像（parts-transcript.mjs、dsh 的 session-log.mjs）都在状态目录的 transcripts/ 下；宿主自己的文件一概不碰
  #isMirror(path) {
    const inside = relative(join(this.config.stateRoot, "transcripts"), path);
    return Boolean(inside) && !inside.startsWith("..") && !isAbsolute(inside);
  }

  async #locked(adapter, input, callback) {
    const nativeSessionId = adapter.nativeSessionId(input);
    const transcriptPath = typeof adapter.transcriptPath === "function" ? adapter.transcriptPath(input) : null;
    const hostSessionId = typeof adapter.hostSessionId === "function" ? adapter.hostSessionId(input) : null;
    return this.#lockedSession(adapter, nativeSessionId, () => adapter.conversationId(input), async (state) => {
      // 记下 transcript 路径与宿主原样的会话 id（由宿主适配器给）：会话状态退场时要看宿主那边它还在不在（26 号清单 7.4）
      const recorded = {};
      if (typeof transcriptPath === "string" && transcriptPath && state.transcriptPath !== transcriptPath) recorded.transcriptPath = transcriptPath;
      if (typeof hostSessionId === "string" && hostSessionId && state.hostSessionId !== hostSessionId) recorded.hostSessionId = hostSessionId;
      if (Object.keys(recorded).length > 0) {
        state = { ...state, ...recorded };
        await writeState(this.config.stateRoot, adapter.host, nativeSessionId, state);
      }
      return callback(state);
    });
  }

  async #lockedSession(adapter, nativeSessionId, conversationId, callback) {
    return withSessionLock(this.config.stateRoot, adapter.host, nativeSessionId, async () => {
      let state = await readState(this.config.stateRoot, adapter.host, nativeSessionId);
      if (state == null) {
        state = {
          nativeSessionId,
          conversationId: conversationId(),
          startedOn: utcDate(),
          protocol: adapter.protocol,
          nextSequence: 0,
          acknowledgedTranscriptCursor: null,
          injectionReceipts: [],
        };
        await writeState(this.config.stateRoot, adapter.host, nativeSessionId, state);
      }
      return callback(state);
    });
  }

  async #drainSession(adapter, nativeSessionId, { limit, parts: partsSupported, workspaceScope = false }) {
    let drained = 0;
    while (true) {
      const decision = await this.#lockedSession(
        adapter,
        nativeSessionId,
        () => { throw new Error("cannot reconstruct a missing state for an orphaned outbox"); },
        async (state) => {
          const items = await listOutbox(this.config.stateRoot, adapter.host, nativeSessionId);
          const item = items[0];
          if (item == null) return { kind: "done", state };
          if (item.status === "blocked") return { kind: "blocked", state, item };
          if (item.status === "queued") return { kind: "cursor", state, item };
          if (item.status === "inflight" && claimIsActive(item)) return { kind: "busy", state, item };
          // 单独一轮仍超过本地服务的请求体上限：本地服务有 remember_parts_v1 就把这一批的请求体分块上传；
          // 没有就不送（送了也是不可重试的 413），标 blocked 并写明这一批多大、超了多少；
          // 首次认领即冻结 wireIncludeCwd，避免重试期服务能力切换导致同 deliveryId 请求体漂移 409
          const includeCwd = typeof item.wireIncludeCwd === "boolean" ? item.wireIncludeCwd : workspaceScope;
          const body = rememberBody(item, { includeCwd });
          const bytes = Buffer.byteLength(body);
          let parts = null;
          if (bytes > limit) {
            if (!partsSupported) {
              await blockOutboxItem(
                this.config.stateRoot,
                item,
                `request_too_large: this batch is ${bytes} bytes (${megabytes(bytes)}), over the local service limit of ${limit} bytes (${megabytes(limit)}) by ${bytes - limit} bytes; a single turn is never split, and this local service has no ${REMEMBER_PARTS_FEATURE} to upload it in parts`,
              );
              return { kind: "blocked", state, item };
            }
            parts = splitRememberBody(item.deliveryId, body, limit);
          }
          const claimToken = randomUUID();
          // 分块上传要送几次请求：租约按次数放长，免得送到一半被另一个进程认领走
          const timeoutMs = this.config.timeoutMs || 15_000;
          const leaseMs = Math.max(30_000, timeoutMs * 3) + timeoutMs * Math.max(0, (parts?.length ?? 1) - 1);
          const claimed = await claimOutboxItem(this.config.stateRoot, item, claimToken, leaseMs, { includeCwd });
          return { kind: "deliver", state, item: claimed, claimToken, parts, includeCwd };
        },
      );
      if (decision.kind === "done") return { state: decision.state, drained };
      if (decision.kind === "blocked") return { state: decision.state, blocked: decision.item.id, drained };
      if (decision.kind === "busy") return { state: decision.state, pending: decision.item.id, retryable: true, drained };
      if (decision.kind === "cursor") {
        const cursor = await this.service.cursor(decision.state.conversationId, decision.state.startedOn);
        if (!cursor.ok) return { state: decision.state, pending: decision.item.id, retryable: cursor.retryable, drained };
        const nextSequence = cursor.result?.next_sequence;
        if (!Number.isSafeInteger(nextSequence) || nextSequence < 0) {
          await this.#blockCurrent(adapter, nativeSessionId, decision.item.id, "service returned an invalid cursor");
          return { state: decision.state, blocked: decision.item.id, drained };
        }
        if (nextSequence < decision.state.nextSequence) {
          await this.#blockCurrent(adapter, nativeSessionId, decision.item.id, "service cursor moved behind acknowledged plugin state");
          return { state: decision.state, blocked: decision.item.id, drained };
        }
        await this.#lockedSession(adapter, nativeSessionId, () => "", async (state) => {
          const current = (await listOutbox(this.config.stateRoot, adapter.host, nativeSessionId))[0];
          if (current?.id !== decision.item.id || current.status !== "queued") return;
          await bindOutboxItem(this.config.stateRoot, current, nextSequence);
          if (nextSequence !== state.nextSequence) {
            await writeState(this.config.stateRoot, adapter.host, nativeSessionId, { ...state, nextSequence });
          }
        });
        continue;
      }
      const response = decision.parts == null
        ? await this.service.remember(decision.item, { includeCwd: decision.includeCwd })
        : await sendRememberParts(this.service, decision.parts);
      const result = await this.#lockedSession(adapter, nativeSessionId, () => "", async (state) => {
        const current = (await listOutbox(this.config.stateRoot, adapter.host, nativeSessionId))[0];
        if (current?.id !== decision.item.id || current.claimToken !== decision.claimToken) {
          return { kind: "superseded", state };
        }
        if (!response.ok) {
          if (!response.retryable) {
            await blockOutboxItem(this.config.stateRoot, current, response.error, decision.claimToken);
            return { kind: "blocked", state };
          }
          await releaseOutboxItem(this.config.stateRoot, current, decision.claimToken);
          return { kind: "retry", state };
        }
        const nextSequence = response.result?.next_sequence;
        const zeroAdvanceIgnored = nextSequence === current.startSequence && Number(response.result?.ignored_items) > 0;
        if (!Number.isSafeInteger(nextSequence) || (nextSequence <= current.startSequence && !zeroAdvanceIgnored)) {
          await blockOutboxItem(
            this.config.stateRoot,
            current,
            "service returned an invalid remember acknowledgement",
            decision.claimToken,
          );
          return { kind: "blocked", state };
        }
        const updated = {
          ...state,
          nextSequence,
          acknowledgedTranscriptCursor: current.transcriptEndCursor,
        };
        await writeState(this.config.stateRoot, adapter.host, nativeSessionId, updated);
        await acknowledgeOutboxItem(this.config.stateRoot, current, decision.claimToken);
        return { kind: "ack", state: updated };
      });
      if (result.kind === "ack") { drained += 1; continue; }
      if (result.kind === "blocked") return { state: result.state, blocked: decision.item.id, drained };
      return { state: result.state, pending: decision.item.id, retryable: true, drained };
    }
  }

  async #blockCurrent(adapter, nativeSessionId, itemId, reason) {
    await this.#lockedSession(adapter, nativeSessionId, () => "", async () => {
      const current = (await listOutbox(this.config.stateRoot, adapter.host, nativeSessionId))[0];
      if (current?.id === itemId) await blockOutboxItem(this.config.stateRoot, current, reason);
    });
  }
}
