import { createHash } from "node:crypto";
import { appendFile, mkdir, open, readFile, readdir } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import * as zlib from "node:zlib";
import { safeIdentifier } from "./shared/host-adapter.mjs";
import { dropTornTail } from "./shared/parts-transcript.mjs";
import { withSessionLock } from "./shared/state-store.mjs";

const HEADER_READ_CHUNK_BYTES = 4 * 1024;
const MAX_HEADER_LINE_BYTES = 1024 * 1024;

// DeepSeek Harness（deepseek-ai/deepseek-harness，MIT）的会话日志（dsh-session-persistence-jsonl，0.2.1-rc.2 源码）：
//   $DSH_HOME/sessions/--<规范化 cwd>--/<转义后的会话 id>/session.v<N>.jsonl[.zstd]
// 取版本号最高的那一代；默认是首尾相接、带校验和的 Zstandard 帧，`compression: 'none'` 时是纯文本。第一行是会话头，
// 之后一行一个事件 {type, seq, time, data}。hook 桥给 hook 的 transcript_path 永远是空串，所以插件自己找、自己解。
// 待实测：当前一代行格式里"无损来源序列"的写法与文档里的事件信封是否一字不差。

export function sessionsRoot(env = process.env) {
  return join(env.DSH_HOME || join(env.HOME || homedir(), ".dsh"), "sessions");
}

// 会话 id → 一个安全路径段（与 dsh 的 encodeSegment 同一规则）
export function encodeSegment(raw) {
  if (raw === ".") return "~002E";
  if (raw === "..") return "~002E~002E";
  let out = "";
  for (let index = 0; index < raw.length; index += 1) {
    const code = raw.charCodeAt(index);
    const ch = String.fromCharCode(code);
    out += ch !== "~" && /^[A-Za-z0-9._-]$/.test(ch) ? ch : `~${code.toString(16).toUpperCase().padStart(4, "0")}`;
  }
  return out;
}

// 不按 cwd 去算项目目录（cwd 中途可能换过）：在各项目目录下找这个会话的目录
export async function findSessionLog(sessionId, root) {
  const segment = encodeSegment(sessionId);
  let projects;
  try { projects = await readdir(root, { withFileTypes: true }); }
  catch (error) { if (error?.code === "ENOENT") return null; throw error; }
  for (const project of projects.filter((entry) => entry.isDirectory())) {
    const directory = join(root, project.name, segment);
    let names;
    try { names = await readdir(directory); }
    catch (error) { if (error?.code === "ENOENT" || error?.code === "ENOTDIR") continue; throw error; }
    const generations = names
      .map((name) => ({ name, match: name.match(/^session(?:\.v(\d+))?\.jsonl(\.zstd)?$/) }))
      .filter((item) => item.match)
      .map((item) => ({ path: join(directory, item.name), version: Number(item.match[1] ?? 0), zstd: Boolean(item.match[2]) }))
      .sort((left, right) => right.version - left.version || Number(right.zstd) - Number(left.zstd));
    if (generations.length > 0) return generations[0];
  }
  return null;
}

// 压缩日志是一帧接一帧（每批事件一帧），Node 的 zstdDecompressSync 只解第一帧：按 zstd 帧格式（RFC 8878 第 3.1 节）
// 自己切出每一帧的边界再逐帧解。最后一帧写到一半（崩溃）就不要它——dsh 下次写入前会把它修好，下一轮再读。
export function zstdFrames(buffer) {
  const frames = [];
  let offset = 0;
  while (offset < buffer.length) {
    const start = offset;
    if (buffer.length - offset < 5) break;
    if (buffer.readUInt32LE(offset) !== 0xfd2fb528) throw new Error(`not a Zstandard frame at byte ${offset}`);
    const descriptor = buffer.readUInt8(offset + 4);
    offset += 5;
    const contentSizeFlag = descriptor >>> 6;
    const singleSegment = (descriptor & 0x20) !== 0;
    const checksum = (descriptor & 0x04) !== 0;
    const dictionaryBytes = [0, 1, 2, 4][descriptor & 0x03];
    const contentSizeBytes = contentSizeFlag === 0 ? (singleSegment ? 1 : 0) : 1 << contentSizeFlag;
    offset += (singleSegment ? 0 : 1) + dictionaryBytes + contentSizeBytes;
    let complete = false;
    while (offset + 3 <= buffer.length) {
      const header = buffer.readUIntLE(offset, 3);
      offset += 3;
      const blockType = (header >>> 1) & 0x03;
      offset += blockType === 0x01 ? 1 : header >>> 3; // RLE 块只带一个字节
      if (offset > buffer.length) break;
      if ((header & 1) !== 0) { complete = true; break; }
    }
    if (complete && checksum) offset += 4;
    if (!complete || offset > buffer.length) break;
    frames.push(buffer.subarray(start, offset));
  }
  return frames;
}

// 解出完整的行：末尾没换行的残缺半行继续等待；中间已完整换行却解析失败的坏行立刻在该连续可解析边界停止并报错，
// 绝不跳过中间坏行把后续高序号事件推进水位
export function decodeLog(buffer, zstd) {
  // zstd 要 Node ≥ 22.15：按名字导入在更老的 Node 上整个模块都加载不了，所以用到时才查
  if (zstd && typeof zlib.zstdDecompressSync !== "function") {
    throw new Error(`dsh session log is zstd-compressed; Node ${process.version} has no zstd (needs >= 22.15)`);
  }
  const text = zstd
    ? zstdFrames(buffer).map((frame) => zlib.zstdDecompressSync(frame).toString("utf8")).join("")
    : buffer.toString("utf8");
  const lines = text.split("\n");
  if (!text.endsWith("\n")) lines.pop();
  const records = [];
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index];
    if (!line.trim()) continue;
    try {
      records.push(JSON.parse(line));
    } catch (error) {
      throw Object.assign(
        new Error(`dsh session log line ${index + 1} is invalid JSON`, { cause: error }),
        { lineNumber: index + 1, validRecords: records },
      );
    }
  }
  return records;
}

// 从流式块里找出第一条非空完整行（遇到第一个换行且非空白即停），避免把整份 .jsonl / .jsonl.zstd 全部读入或解压
function createFirstLineScanner(maxBytes) {
  let chunks = [];
  let lineBytes = 0;
  let lineNumber = 1;
  let found = null;
  let overflow = null;

  return {
    get found() { return found; },
    get overflow() { return overflow; },
    push(chunk) {
      let start = 0;
      while (start < chunk.length && found == null && overflow == null) {
        const newline = chunk.indexOf(0x0a, start);
        if (newline < 0) {
          const slice = chunk.subarray(start);
          lineBytes += slice.length;
          if (lineBytes > maxBytes) {
            overflow = new Error(`dsh session log header line ${lineNumber} exceeds ${maxBytes} bytes`);
            return;
          }
          chunks.push(Buffer.from(slice));
          return;
        }
        let end = newline;
        if (end > start && chunk[end - 1] === 0x0d) end -= 1;
        const piece = chunk.subarray(start, end);
        lineBytes += piece.length;
        if (lineBytes > maxBytes) {
          overflow = new Error(`dsh session log header line ${lineNumber} exceeds ${maxBytes} bytes`);
          return;
        }
        chunks.push(Buffer.from(piece));
        const raw = Buffer.concat(chunks);
        const text = raw.length > 0 && raw[raw.length - 1] === 0x0d
          ? raw.subarray(0, raw.length - 1).toString("utf8")
          : raw.toString("utf8");
        if (text.trim()) {
          found = { line: text, lineNumber };
          return;
        }
        lineNumber += 1;
        chunks = [];
        lineBytes = 0;
        start = newline + 1;
      }
    },
  };
}

async function readFirstLinePlain(handle, maxBytes) {
  const scanner = createFirstLineScanner(maxBytes);
  const buffer = Buffer.alloc(HEADER_READ_CHUNK_BYTES);
  let position = 0;
  while (scanner.found == null && scanner.overflow == null) {
    const { bytesRead } = await handle.read(buffer, 0, buffer.length, position);
    if (bytesRead === 0) break;
    position += bytesRead;
    scanner.push(buffer.subarray(0, bytesRead));
  }
  if (scanner.overflow) throw scanner.overflow;
  return scanner.found;
}

const ZSTD_MAGIC = Buffer.from([0x28, 0xb5, 0x2f, 0xfd]);

async function readFirstLineZstd(handle, maxBytes) {
  if (typeof zlib.createZstdDecompress !== "function") {
    throw new Error(`dsh session log is zstd-compressed; Node ${process.version} has no zstd (needs >= 22.15)`);
  }
  const scanner = createFirstLineScanner(maxBytes);
  const dec = zlib.createZstdDecompress({ chunkSize: HEADER_READ_CHUNK_BYTES });
  let streamError = null;
  try {
    dec.on("data", (chunk) => {
      if (scanner.found != null || scanner.overflow != null) return;
      scanner.push(chunk);
      if (scanner.found != null || scanner.overflow != null) dec.destroy();
    });
    dec.on("error", (error) => { streamError = error; });
    const buffer = Buffer.alloc(HEADER_READ_CHUNK_BYTES);
    let position = 0;
    let prefix = Buffer.alloc(0);
    while (scanner.found == null && scanner.overflow == null && !dec.destroyed && !streamError) {
      const { bytesRead } = await handle.read(buffer, 0, buffer.length, position);
      if (bytesRead === 0) break;
      const slice = Buffer.from(buffer.subarray(0, bytesRead));
      if (prefix.length < 5) prefix = Buffer.concat([prefix, slice.subarray(0, 5 - prefix.length)]);
      position += bytesRead;
      await new Promise((resolve) => {
        if (dec.destroyed || streamError) { resolve(); return; }
        const done = () => { dec.off("close", done); dec.off("error", done); resolve(); };
        dec.once("close", done);
        dec.once("error", done);
        dec.write(slice, done);
      });
    }
    if (scanner.found == null && scanner.overflow == null && !dec.destroyed && !streamError) {
      // 刚建文件写到不足 5 字节的半帧头与 zstdFrames 口径一致：按未写完等待，不报错
      if (position > 0 && position < 5 && ZSTD_MAGIC.subarray(0, position).equals(prefix)) {
        return null;
      }
      await new Promise((resolve) => {
        const done = () => { dec.off("end", done); dec.off("close", done); dec.off("error", done); resolve(); };
        dec.once("end", done);
        dec.once("close", done);
        dec.once("error", done);
        dec.end();
      });
    }
    if (scanner.overflow) throw scanner.overflow;
    if (scanner.found != null) return scanner.found;
    if (streamError) {
      // 若魔数合法且首帧还没写完整（任意长度半帧截断），按未写完等待，与 zstdFrames 丢弃残尾帧同口径
      if (prefix.length >= 4 && prefix.subarray(0, 4).equals(ZSTD_MAGIC)) {
        if (position < 5) return null;
        if (position <= maxBytes) {
          const sample = Buffer.alloc(position);
          let offset = 0;
          while (offset < position) {
            const { bytesRead } = await handle.read(sample, offset, position - offset, offset);
            if (bytesRead === 0) break;
            offset += bytesRead;
          }
          if (zstdFrames(sample.subarray(0, offset)).length === 0) return null;
        }
      }
      throw streamError;
    }
    return null;
  } finally {
    if (!dec.destroyed) dec.destroy();
  }
}

// 流式只读第一行会话头（读到第一个换行即停，不解压整份 .jsonl.zstd）
export async function readHeaderFromFile(path, zstd, maxBytes = MAX_HEADER_LINE_BYTES) {
  let handle;
  try { handle = await open(path, "r"); }
  catch (error) { if (error?.code === "ENOENT") return null; throw error; }
  try {
    const first = zstd
      ? await readFirstLineZstd(handle, maxBytes)
      : await readFirstLinePlain(handle, maxBytes);
    if (first == null) return null;
    let parsed;
    try { parsed = JSON.parse(first.line); }
    catch (error) {
      throw Object.assign(
        new Error(`dsh session log line ${first.lineNumber} is invalid JSON`, { cause: error }),
        { lineNumber: first.lineNumber, validRecords: [] },
      );
    }
    return parsed && typeof parsed === "object" && !Number.isFinite(parsed.seq) ? parsed : null;
  } finally {
    await handle.close();
  }
}

export async function readSessionHeader(sessionId, env = process.env) {
  const log = await findSessionLog(sessionId, sessionsRoot(env));
  if (!log) return null;
  return readHeaderFromFile(log.path, log.zstd);
}

export async function readSessionLog(sessionId, env = process.env) {
  const log = await findSessionLog(sessionId, sessionsRoot(env));
  if (!log) return { header: null, events: [] };
  const records = decodeLog(await readFile(log.path), log.zstd);
  const header = records.find((record) => record && !Number.isFinite(record.seq)) ?? null;
  return { header, events: records.filter((record) => Number.isFinite(record?.seq) && typeof record?.type === "string") };
}

export function mirrorPath(stateRoot, sessionId) {
  const key = createHash("sha256").update(`dsh\n${sessionId}`).digest("hex");
  return join(stateRoot, "transcripts", "dsh", `${key}.jsonl`);
}

// 把 dsh 会话头里的 cwd 保留进本地镜像（type: "session"，与服务端 workspaces._dsh 口径对齐）
function sessionHeaderRecord(header) {
  if (!header || typeof header !== "object") return null;
  if (typeof header.cwd !== "string" || !header.cwd.trim()) return null;
  return { ...header, type: "session" };
}

// 事件按 seq 单调：读水位、去重、补写会话头（cwd）、截断残尾与追加收进同一把跨进程会话锁，避免前后台并发双写重复 seq
export async function mirrorEvents(stateRoot, sessionId, events, header = null) {
  const path = mirrorPath(stateRoot, sessionId);
  return withSessionLock(stateRoot, "dsh", safeIdentifier(sessionId), async () => {
    let last = -Infinity;
    let hasSessionHeader = false;
    try {
      const content = await readFile(path, "utf8");
      const lines = content.split("\n");
      if (!content.endsWith("\n")) lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const parsed = JSON.parse(line);
          if (parsed?.type === "session" && typeof parsed?.cwd === "string" && parsed.cwd.trim()) {
            hasSessionHeader = true;
          }
          if (Number.isFinite(parsed?.seq) && parsed.seq > last) last = parsed.seq;
        } catch {}
      }
    } catch (error) { if (error?.code !== "ENOENT") throw error; }
    const fresh = [];
    for (const event of [...(Array.isArray(events) ? events : [])].sort((left, right) => left.seq - right.seq)) {
      if (!Number.isFinite(event?.seq) || event.seq <= last) continue;
      last = event.seq;
      fresh.push(event);
    }
    const headerRecord = !hasSessionHeader && fresh.length > 0 ? sessionHeaderRecord(header) : null;
    if (fresh.length > 0) {
      await mkdir(join(stateRoot, "transcripts", "dsh"), { recursive: true, mode: 0o700 });
      await dropTornTail(path);
      const records = headerRecord ? [headerRecord, ...fresh] : fresh;
      await appendFile(path, `${records.map((record) => JSON.stringify(record)).join("\n")}\n`, { mode: 0o600 });
    }
    return { path, appended: fresh.length, headerMirrored: headerRecord != null };
  });
}
