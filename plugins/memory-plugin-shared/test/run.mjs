import { spawn } from "node:child_process";
import { readdir } from "node:fs/promises";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const PLUGINS = join(HERE, "..", "..");
const ISOLATION = "isolation.test.mjs";

function windowsConcurrencyArgs() {
  if (process.platform !== "win32") return [];
  const [major, minor] = process.versions.node.split(".").map(Number);
  const supported = major >= 21 || (major === 20 && minor >= 10) || (major === 18 && minor >= 19);
  return supported ? ["--test-concurrency=2"] : [];
}

function runNodeTest(files) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["--test", ...windowsConcurrencyArgs(), ...files], { cwd: PLUGINS, stdio: "inherit" });
    child.once("error", reject);
    child.once("close", (code, signal) => resolve(code ?? (signal ? 1 : 0)));
  });
}

const all = (await readdir(HERE)).filter((name) => name.endsWith(".test.mjs")).sort();
const mainFiles = all.filter((name) => name !== ISOLATION).map((name) => join("memory-plugin-shared", "test", name));
const isolationFile = join("memory-plugin-shared", "test", ISOLATION);

// 先跑完常规测试，再单独跑 isolation.test.mjs（后者会在子进程里把其余测试在隔离环境重跑一遍；
// 串行拆开避免 4 核 CI 上外层与内层 2 倍全套并发互踩导致 Windows PowerShell/子进程拥堵）
const mainCode = await runNodeTest(mainFiles);
if (mainCode !== 0) process.exit(mainCode);
const isoCode = await runNodeTest([isolationFile]);
process.exit(isoCode);
