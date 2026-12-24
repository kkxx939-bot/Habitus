// GENERATED FROM plugins/memory-plugin-shared/lib. DO NOT EDIT.
import { createHash } from "node:crypto";

// 注进上下文的两种块：记忆上下文、提醒指令（裁定 64 第 1 条）。回收转写时按回执一并剥掉，免得下一轮被当成会话吃回去。
export const INJECTION_TAGS = ["habitus-memory-context", "habitus-reminder"];
const NONCE = /^[0-9a-f]{32}$/;
const DIGEST = /^[0-9a-f]{64}$/;
const FALLBACK_INJECTION_BLOCK = /<(habitus-memory-context|habitus-reminder) receipt="([0-9a-f]{32})">\r?\n([^\r\n]+)\r?\n<\/\1>/g;

export function encodeContextPayload(value) {
  return JSON.stringify({
    format: "habitus_memory_context_v1",
    content: String(value),
  }).replaceAll("<", "\\u003c").replaceAll(">", "\\u003e");
}

function digest(value) {
  return createHash("sha256").update(value).digest("hex");
}

function normalizeReceipts(values) {
  if (!Array.isArray(values)) return [];
  return values.filter((value) => (
    value
    && (value.nonce === null || NONCE.test(value.nonce))
    && DIGEST.test(value.digest)
  ));
}

// 兜底剥离只认插件自己用 encodeContextPayload 产出的规范包装块：
// - 必须带 32 位十六进制 receipt nonce，且该 nonce 不在已知回执集合里（在集合里但摘要没对上的说明内容被改过，按原样保留）
// - 正文行不含原始 < / >，解析后恰好只有 { format: "habitus_memory_context_v1", content: string }，且与规范编码一字不差
function isCanonicalInjectionPayload(rawLine) {
  if (rawLine.includes("<") || rawLine.includes(">")) return false;
  let parsed;
  try { parsed = JSON.parse(rawLine); } catch { return false; }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return false;
  const keys = Object.keys(parsed);
  if (keys.length !== 2 || parsed.format !== "habitus_memory_context_v1" || typeof parsed.content !== "string") {
    return false;
  }
  return encodeContextPayload(parsed.content) === rawLine;
}

function stripText(value, receipts, knownNonces, hasLegacyReceipt) {
  if (!hasLegacyReceipt && !value.includes("<habitus-")) return { value, removed: false };
  let result = value;
  let removed = false;
  for (const receipt of receipts) {
    if (receipt.nonce === null) {
      if (digest(result) === receipt.digest) {
        result = "";
        removed = true;
      }
      continue;
    }
    for (const tag of INJECTION_TAGS) {
      const startMarker = `<${tag} receipt="${receipt.nonce}">`;
      const endMarker = `</${tag}>`;
      let offset = 0;
      while (offset < result.length) {
        const start = result.indexOf(startMarker, offset);
        if (start < 0) break;
        const endStart = result.indexOf(endMarker, start + startMarker.length);
        if (endStart < 0) break;
        const end = endStart + endMarker.length;
        const candidate = result.slice(start, end);
        if (digest(candidate) === receipt.digest) {
          result = result.slice(0, start) + result.slice(end);
          removed = true;
          offset = start;
        } else {
          offset = start + startMarker.length;
        }
      }
    }
  }
  if (result.includes("<habitus-")) {
    result = result.replace(FALLBACK_INJECTION_BLOCK, (match, _tag, nonce, rawLine) => {
      if (knownNonces.has(nonce) || !isCanonicalInjectionPayload(rawLine)) return match;
      removed = true;
      return "";
    });
  }
  return { value: result, removed };
}

function stripValue(value, receipts, knownNonces, hasLegacyReceipt) {
  if (typeof value === "string") return stripText(value, receipts, knownNonces, hasLegacyReceipt);
  if (Array.isArray(value)) {
    let removed = false;
    const result = value.map((item) => {
      const stripped = stripValue(item, receipts, knownNonces, hasLegacyReceipt);
      removed ||= stripped.removed;
      return stripped.value;
    });
    return { value: removed ? result : value, removed };
  }
  if (value && typeof value === "object") {
    let removed = false;
    const result = {};
    for (const [key, item] of Object.entries(value)) {
      const stripped = stripValue(item, receipts, knownNonces, hasLegacyReceipt);
      removed ||= stripped.removed;
      result[key] = stripped.value;
    }
    return { value: removed ? result : value, removed };
  }
  return { value, removed: false };
}

export function stripInjectionReceipts(value, receiptValues) {
  const receipts = normalizeReceipts(receiptValues);
  const knownNonces = new Set();
  let hasLegacyReceipt = false;
  for (const receipt of receipts) {
    if (receipt.nonce === null) hasLegacyReceipt = true;
    else knownNonces.add(receipt.nonce);
  }
  return stripValue(value, receipts, knownNonces, hasLegacyReceipt);
}

export function hasMeaningfulMessageContent(value) {
  if (typeof value === "string") return Boolean(value.trim());
  if (!Array.isArray(value)) return value != null;
  return value.some((item) => {
    if (typeof item === "string") return Boolean(item.trim());
    if (!item || typeof item !== "object") return item != null;
    if (typeof item.text === "string") return Boolean(item.text.trim());
    return !["input_text", "output_text", "text"].includes(item.type);
  });
}

export function requireInjectionReceipt(value) {
  if (!value || !NONCE.test(value.nonce || "") || !DIGEST.test(value.digest || "")) {
    throw new Error("injection receipt is invalid");
  }
  return Object.freeze({ nonce: value.nonce, digest: value.digest });
}
