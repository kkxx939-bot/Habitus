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

const mainCode = await runNodeTest(mainFiles);
if (mainCode !== 0) process.exit(mainCode);
const isoCode = await runNodeTest([isolationFile]);
process.exit(isoCode);
