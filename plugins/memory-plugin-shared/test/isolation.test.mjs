import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readdir } from "node:fs/promises";
import { basename, dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { isolatedEnv } from "./support/isolated-env.mjs";

const HERE = dirname(fileURLToPath(import.meta.url));
const PLUGINS = join(HERE, "..", "..");

const POWERSHELL_CACHE = ["AppData", "Local", "Microsoft", "Windows", "PowerShell"];
const WINDOWS_ONLY_EMPTY = ["AppData\\Roaming"];

function powershellCache(entry) {
  if (process.platform !== "win32") return false;
  if (WINDOWS_ONLY_EMPTY.includes(entry)) return true;
  const parts = entry.split("\\");
  const shared = Math.min(parts.length, POWERSHELL_CACHE.length);
  return parts.slice(0, shared).every((part, index) => part === POWERSHELL_CACHE[index]);
}

function formatFailureDetails(stdout, stderr) {
  const lines = stdout.split("\n");
  const details = [];
  let inFailureYaml = false;
  for (const line of lines) {
    const trimmed = line.trim();
    if (/^not ok\b/.test(trimmed)) {
      details.push(line);
      inFailureYaml = true;
      continue;
    }
    if (inFailureYaml) {
      if (line.startsWith("  ")) {
        details.push(line);
        if (trimmed === "...") inFailureYaml = false;
        continue;
      }
      inFailureYaml = false;
    }
    if (/^# (pass|fail)\b/.test(trimmed)) details.push(line);
  }
  if (stderr.trim()) details.push("--- stderr ---", stderr.trim());
  return details.join("\n");
}

function windowsConcurrencyArgs() {
  if (process.platform !== "win32") return [];
  const [major, minor] = process.versions.node.split(".").map(Number);
  const supported = major >= 21 || (major === 20 && minor >= 10) || (major === 18 && minor >= 19);
  return supported ? ["--test-concurrency=2"] : [];
}

test("no plugin test reaches a host command or the home directory it inherits", { timeout: 300_000 }, async (t) => {
  const isolated = await isolatedEnv(t);
  const env = { ...isolated.env };
  delete env.HABITUS_PLUGIN_STATE_DIR;
  const files = (await readdir(HERE))
    .filter((name) => name.endsWith(".test.mjs") && name !== basename(fileURLToPath(import.meta.url)))
    .sort()
    .map((name) => join("memory-plugin-shared", "test", name));
  const result = await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["--test", "--test-reporter=tap", ...windowsConcurrencyArgs(), ...files], {
      cwd: PLUGINS, env, stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    child.stdout.setEncoding("utf8").on("data", (chunk) => { stdout += chunk; });
    child.stderr.setEncoding("utf8").on("data", (chunk) => { stderr += chunk; });
    child.once("error", reject);
    child.once("close", (code) => resolve({ code, stdout, stderr }));
  });
  assert.equal(result.code, 0, formatFailureDetails(result.stdout, result.stderr));
  assert.match(result.stdout, /^# fail 0$/m);
  assert.deepEqual(await isolated.calls(), [], "a test ran a host command from the inherited PATH");
  const written = (await readdir(isolated.home, { recursive: true })).filter((entry) => !powershellCache(entry));
  assert.deepEqual(written, [], "a test wrote into the inherited HOME");
});
