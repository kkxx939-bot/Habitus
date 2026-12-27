// GENERATED FROM plugins/memory-plugin-shared/lib. DO NOT EDIT.
import { createHash } from "node:crypto";
import { appendFile, mkdir, open, readFile, rm, stat, truncate } from "node:fs/promises";
import { join } from "node:path";
import { completedTurns, safeIdentifier } from "./host-adapter.mjs";
import { stripInjectionReceipts } from "./injection-receipt.mjs";
import { stripMedia } from "./media.mjs";
import { isRecallWorkspaceTool } from "./recall-workspace.mjs";
import { withSessionLock } from "./state-store.mjs";

// "消息 + 片段"型宿主（OpenCode、ZCode：一条消息 {info, parts}，会话不落成文件、要从宿主的 API 或库里拿）的转写镜像：
// 把已完成的消息按顺序镜像成本地 JSONL，之后与 Codex / Claude Code 同一条路——按游标读增量、进 outbox、送回服务。
// 只追加不改写：共享库的游标按"文件前缀不变"认增量。不镜像的：压缩写的摘要和压缩后重放的原话（不是他和 agent 说的话）；
// 附件、读图的 data: base64 换成占位（media.mjs；服务端用不上，留着会把镜像撑大）。

export function transcriptPath(stateRoot, sessionId, host) {
  const key = createHash("sha256").update(`${host}\n${sessionId}`).digest("hex");
  return join(stateRoot, "transcripts", host, `${key}.jsonl`);
}

function stripRecallParts(record) {
  if (!Array.isArray(record?.parts)) return record;
  const filtered = record.parts.filter((part) => !(part?.type === "tool" && isRecallWorkspaceTool(part?.tool)));
  if (filtered.length === record.parts.length) return record;
  return { ...record, parts: filtered };
}

const ZCODE_HOOK_CONTEXT_PREFIX = /^\s*(?:UserPromptSubmit|SessionStart|Stop) hook additional context:/;

function hasPersistablePartsMessage(record, { stripHookContextPrefix = false } = {}) {
  const info = record?.info;
  if (!info || typeof info !== "object") return false;
  if (info.summary === true || info.mode === "compaction") return false;
  if (info.role === "assistant" && info.error && typeof info.error === "object") return true;
  if (!Array.isArray(record.parts)) return false;
  return record.parts.some((part) => {
    if (
      part?.type === "text"
      && part.synthetic !== true
      && part.ignored !== true
      && typeof part.text === "string"
      && part.text.trim()
      && (!stripHookContextPrefix || !ZCODE_HOOK_CONTEXT_PREFIX.test(part.text))
    ) {
      return true;
    }
    return info.role === "assistant" && part?.type === "tool" && ["completed", "error"].includes(part?.state?.status);
  });
}

function extractPartsDirAnchor(records) {
  let found = null;
  for (const record of records) {
    const info = record?.info;
    if (!info || typeof info !== "object") continue;
    const path = info.path;
    if (path && typeof path === "object" && (Object.prototype.hasOwnProperty.call(path, "root") || Object.prototype.hasOwnProperty.call(path, "cwd"))) {
      const anchorPath = {};
      if (Object.prototype.hasOwnProperty.call(path, "root")) anchorPath.root = path.root;
      if (Object.prototype.hasOwnProperty.call(path, "cwd")) anchorPath.cwd = path.cwd;
      found = { path: anchorPath };
    } else if (Object.prototype.hasOwnProperty.call(info, "cwd")) {
      found = { cwd: info.cwd };
    }
  }
  return found;
}

function isSpokenPartsUserRecord(record, { stripHookContextPrefix = false } = {}) {
  const info = record?.info;
  if (!info || info.role !== "user" || info.summary === true || info.mode === "compaction") return false;
  if (!Array.isArray(record.parts)) return false;
  return record.parts.some((part) => (
    part?.type === "text"
    && typeof part.text === "string"
    && Boolean(part.text.trim())
    && !part.synthetic
    && !part.ignored
    && !(stripHookContextPrefix && ZCODE_HOOK_CONTEXT_PREFIX.test(part.text))
  ));
}

function hasRelevantPartsDirAnchor(records, opts) {
  return records.some((r) => {
    const info = r?.info;
    if (!info || info.summary === true || info.mode === "compaction") return false;
    if (info.role !== "assistant" && !isSpokenPartsUserRecord(r, opts)) return false;
    return extractPartsDirAnchor([r]) != null;
  });
}

function applyPartsDirAnchorToSlice(records, anchor, opts) {
  if (!anchor || hasRelevantPartsDirAnchor(records, opts)) return records;
  let userIdx = records.findIndex((r) => isSpokenPartsUserRecord(r, opts));
  if (userIdx < 0) userIdx = records.findIndex((r) => r?.info?.role === "user");
  if (userIdx < 0) return records;
  const target = records[userIdx];
  const updated = { ...target, info: { ...target.info, ...anchor } };
  return records.map((r, idx) => (idx === userIdx ? updated : r));
}

// 一轮读到最后一条完成了的助手消息为止（info.time.completed 有了才算完成）；只切在一轮结束处（裁定 69）：OpenCode 每调一次
// 模型是一条助手消息，要接着调工具的那条 finish = "tool-calls"，不切——压缩前送的那一批也不把一轮拆开
export function selectCompletedMessages(records, injectionReceipts, { stripHookContextPrefix = false } = {}) {
  const accepted = [];
  const boundaries = [];
  let turnStart = 0;
  let turnStrippedRecall = false;
  let pendingDirAnchor = null;
  for (let index = 0; index < records.length; index += 1) {
    const record = records[index];
    if (record == null) continue;
    const afterReceipt = stripInjectionReceipts(record, injectionReceipts).value;
    const cleaned = stripRecallParts(afterReceipt);
    if (cleaned !== afterReceipt) turnStrippedRecall = true;
    accepted.push(cleaned);
    if (
      record?.info?.role === "assistant"
      && Number.isFinite(record?.info?.time?.completed)
      && record?.info?.finish !== "tool-calls"
    ) {
      const slice = accepted.slice(turnStart);
      if (turnStrippedRecall && !slice.some((item) => hasPersistablePartsMessage(item, { stripHookContextPrefix }))) {
        const anchor = extractPartsDirAnchor(slice);
        if (anchor != null) pendingDirAnchor = anchor;
        accepted.length = turnStart;
      } else if (pendingDirAnchor != null && slice.some((item) => hasPersistablePartsMessage(item, { stripHookContextPrefix }))) {
        const anchored = applyPartsDirAnchorToSlice(slice, pendingDirAnchor, { stripHookContextPrefix });
        accepted.splice(turnStart, slice.length, ...anchored);
        pendingDirAnchor = null;
      }
      boundaries.push({ consumedCount: index + 1, recordCount: accepted.length });
      turnStart = accepted.length;
      turnStrippedRecall = false;
    }
  }
  const result = completedTurns(accepted, boundaries);
  return pendingDirAnchor != null
    ? { ...result, carryCwdAnchor: { kind: "parts", anchor: pendingDirAnchor, stripHookContextPrefix } }
    : result;
}

export class TranscriptMirror {
  constructor(stateRoot, host) {
    this.stateRoot = stateRoot;
    this.host = host;
    this.mirrored = new Map();
    this.queues = new Map();
  }

  // 同一会话的镜像排队做：空闲、压缩、删除几路事件可能同时到，并发追加会把同一批写两遍
  mirror(sessionId, messages) {
    const previous = this.queues.get(sessionId) ?? Promise.resolve();
    const next = previous.catch(() => {}).then(() => this.#mirror(sessionId, messages));
    this.queues.set(sessionId, next);
    next.finally(() => { if (this.queues.get(sessionId) === next) this.queues.delete(sessionId); }).catch(() => {});
    return next;
  }

  // 会话删掉、最后一批送完之后，镜像文件没用了；与写入走同一把跨进程会话锁
  async forget(sessionId) {
    await (this.queues.get(sessionId) ?? Promise.resolve()).catch(() => {});
    await withSessionLock(this.stateRoot, this.host, safeIdentifier(sessionId), async () => {
      this.mirrored.delete(sessionId);
      await rm(transcriptPath(this.stateRoot, sessionId, this.host), { force: true });
    });
  }

  async #mirror(sessionId, messages) {
    const path = transcriptPath(this.stateRoot, sessionId, this.host);
    // 读水位、去重、截断残尾与追加放进同一把跨进程会话锁：ZCode 等命令 hook 每次新建实例也能跨进程互斥，
    // 不会双写重复消息或重复 tool_call_id
    return withSessionLock(this.stateRoot, this.host, safeIdentifier(sessionId), async () => {
      const entry = await this.#seen(sessionId, path);
      const { seen } = entry;
      const lines = [];
      const ids = new Set();
      const list = Array.isArray(messages) ? messages : [];
      const skipped = compactionArtifacts(list);
      for (const [index, message] of list.entries()) {
        const id = message?.info?.id;
        if (typeof id !== "string" || seen.has(id) || ids.has(id) || skipped.has(id)) continue;
        // 还在写的助手消息先不镜像，后面的也不越过它；它后面已经有消息了，说明那一轮早断了（进程崩溃不会补写完成时刻），照常往下
        if (message.info.role === "assistant" && !Number.isFinite(message.info?.time?.completed) && index === list.length - 1) break;
        lines.push(JSON.stringify(slim(message)));
        ids.add(id);
      }
      if (lines.length > 0) {
        await mkdir(join(this.stateRoot, "transcripts", this.host), { recursive: true, mode: 0o700 });
        await dropTornTail(path);
        await appendFile(path, `${lines.join("\n")}\n`, { mode: 0o600 });
        for (const id of ids) seen.add(id); // 写成功才算镜像过；写失败下次重来
        const metadata = await stat(path).catch(() => null);
        if (metadata) {
          this.mirrored.set(sessionId, { seen, identity: `${metadata.dev}:${metadata.ino}`, size: metadata.size, mtimeMs: metadata.mtimeMs });
        } else {
          this.mirrored.delete(sessionId);
        }
      }
      return { path, appended: lines.length };
    });
  }

  async #seen(sessionId, path) {
    let metadata;
    try { metadata = await stat(path); }
    catch (error) {
      if (error?.code === "ENOENT") {
        const fresh = { seen: new Set(), identity: null, size: 0, mtimeMs: 0 };
        this.mirrored.set(sessionId, fresh);
        return fresh;
      }
      throw error;
    }
    const identity = `${metadata.dev}:${metadata.ino}`;
    const cached = this.mirrored.get(sessionId);
    // 只有文件身份、长度和修改时刻都没被别的进程动过时才复用内存缓存；否则在锁内重读磁盘水位
    if (cached && cached.identity === identity && cached.size === metadata.size && cached.mtimeMs === metadata.mtimeMs) {
      return cached;
    }
    const seen = new Set();
    const content = await readFile(path, "utf8");
    const lines = content.split("\n");
    if (!content.endsWith("\n")) lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      try { const id = JSON.parse(line)?.info?.id; if (typeof id === "string") seen.add(id); } catch {}
    }
    const fresh = { seen, identity, size: metadata.size, mtimeMs: metadata.mtimeMs };
    this.mirrored.set(sessionId, fresh);
    return fresh;
  }
}

// 上次追加写到一半（进程被杀、盘满）会留一行残缺的 JSON：截到最后一个换行，否则新内容拼在坏行上、之后每次读都报错。
// 往本地 JSONL 镜像追加前都先过这一步（DeepSeek Harness 的事件镜像也用它）
export async function dropTornTail(path) {
  let handle;
  try { handle = await open(path, "r"); }
  catch (error) { if (error?.code === "ENOENT") return; throw error; }
  try {
    const { size } = await handle.stat();
    if (size === 0) return;
    const tail = Buffer.alloc(Math.min(size, 64 * 1024));
    let end = size;
    while (end > 0) {
      const start = Math.max(0, end - tail.length);
      const { bytesRead } = await handle.read(tail, 0, end - start, start);
      const index = tail.subarray(0, bytesRead).lastIndexOf(0x0a);
      if (end === size && index === bytesRead - 1) return;
      if (index >= 0) { await handle.close(); handle = null; await truncate(path, start + index + 1); return; }
      end = start;
    }
    await handle.close(); handle = null;
    await truncate(path, 0);
  } finally {
    await handle?.close();
  }
}

// 压缩（OpenCode compaction.ts）：一条只有 compaction 段的 user 消息 → summary 为真的助手摘要；只有自动压缩且是上下文溢出触发的
// （compaction 段 auto && overflow），才把压缩前最后那句人话复制成一条新的 user 消息重放，复制时图片 / PDF 这类 file 段换成
// "[Attached <mime>: <文件名>]" 文字段。摘要和重放的那句都不是这一轮新说的，不进转写；手动压缩之后他说的话即使与压缩前一字不差也是新说的。
// ZCode 的压缩不写 summary 为真的助手消息、compaction 段不带 overflow、也不重放原话，这里认不出任何东西，照常镜像
function compactionArtifacts(messages) {
  const skipped = new Set();
  let lastSaid = null;
  let replays = false;
  let pendingReplay = null;
  for (const message of messages) {
    const info = message?.info;
    if (typeof info?.id !== "string") continue;
    const parts = Array.isArray(message.parts) ? message.parts : [];
    if (info.role === "assistant" && (info.summary === true || info.mode === "compaction")) {
      skipped.add(info.id);
      pendingReplay = replays ? lastSaid : null;
      continue;
    }
    if (info.role !== "user") { pendingReplay = null; continue; }
    const compaction = parts.find((part) => part?.type === "compaction");
    if (compaction) { replays = compaction.auto === true && compaction.overflow === true; continue; }
    const said = spokenText(parts.map(asReplayed));
    if (pendingReplay != null && said === pendingReplay) skipped.add(info.id);
    pendingReplay = null;
    if (said) lastSaid = said;
  }
  return skipped;
}

// 重放时 OpenCode 对 file 段的改写（compaction.ts，MessageV2.isMedia：image/* 与 application/pdf）
function asReplayed(part) {
  if (part?.type !== "file" || typeof part.mime !== "string") return part;
  if (!part.mime.startsWith("image/") && part.mime !== "application/pdf") return part;
  return { type: "text", text: `[Attached ${part.mime}: ${part.filename ?? "file"}]` };
}

function spokenText(parts) {
  return parts
    .filter((part) => part?.type === "text" && !part.synthetic && !part.ignored && typeof part.text === "string")
    .map((part) => part.text)
    .join("\n")
    .trim();
}

// 镜像前就把附件、读图的 data: base64 换成占位（media.mjs，与入队时同一份规则）：服务端用不上，留着会把镜像撑大
function slim(message) {
  return { info: message.info, parts: stripMedia(message.parts || []) };
}
