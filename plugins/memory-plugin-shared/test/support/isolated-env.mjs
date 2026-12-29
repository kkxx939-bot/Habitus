import { chmod, mkdir, mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { HARNESS_REGISTRY } from "../../../harnesses.mjs";

const FAKE_CODEX = fileURLToPath(new URL("./fake-codex.mjs", import.meta.url));
const RECORDER = fileURLToPath(new URL("./recorder.mjs", import.meta.url));
const WINDOWS = process.platform === "win32";

const WINDOWS_SHIM_PATHS = { HABITUS_TEST_NODE: process.execPath, HABITUS_TEST_FAKE_CODEX: FAKE_CODEX, HABITUS_TEST_RECORDER: RECORDER };
function windowsShim(...nodeArguments) {
  return `@"%HABITUS_TEST_NODE%" ${nodeArguments.join(" ")} %*\r\n`;
}

async function writeHostCommands(bin, log, fakeCodex) {
  for (const command of new Set(HARNESS_REGISTRY.list().map((definition) => definition.command))) {
    const fake = command === "codex" && fakeCodex;
    if (WINDOWS) {
      await writeFile(join(bin, `${command}.cmd`), fake ? windowsShim('"%HABITUS_TEST_FAKE_CODEX%"') : windowsShim('"%HABITUS_TEST_RECORDER%"', command));
      continue;
    }
    const path = join(bin, command);
    await writeFile(path, fake ? `#!/bin/sh\nexec '${process.execPath}' '${FAKE_CODEX}' "$@"\n` : recorderScript(log));
    await chmod(path, 0o755);
  }
}

function windowsEnv(home) {
  if (!WINDOWS) return {};
  const inherited = (name) => process.env[name];
  return {
    SystemRoot: inherited("SystemRoot"),
    SystemDrive: inherited("SystemDrive"),
    windir: inherited("windir") || inherited("SystemRoot"),
    ComSpec: inherited("ComSpec"),
    PATHEXT: inherited("PATHEXT") || ".COM;.EXE;.BAT;.CMD",
    TEMP: tmpdir(),
    TMP: tmpdir(),
    USERPROFILE: home,
    LOCALAPPDATA: join(home, "AppData", "Local"),
    APPDATA: join(home, "AppData", "Roaming"),
    ...WINDOWS_SHIM_PATHS,
  };
}

function recorderScript(log) {
  return [
    "#!/bin/sh",
    `printf '%s\\t%s\\t%s\\t%s\\n' "\${0##*/}" "$HOME" "$PWD" "$*" >> '${log}'`,
    "exit 127",
    "",
  ].join("\n");
}

async function recordedCalls(log) {
  let text = "";
  try { text = await readFile(log, "utf8"); }
  catch (error) { if (error?.code !== "ENOENT") throw error; }
  return text.split("\n").filter(Boolean).map((line) => {
    const [command, home, cwd, argv] = line.split("\t");
    return { command, home, cwd, argv };
  });
}

async function fakeCodexPids(path) {
  let text = "";
  try { text = await readFile(path, "utf8"); }
  catch (error) { if (error?.code !== "ENOENT") throw error; }
  return text.split("\n").filter(Boolean).map((line) => {
    const [role, pid] = line.split(" ");
    return { role, pid: Number(pid) };
  });
}

export async function isolatedEnv(t, { fakeCodex = false } = {}) {
  const root = await mkdtemp(join(tmpdir(), "habitus-isolated-"));
  const pids = join(root, "fake-codex-pids");
  t.after(async () => {
    for (const { pid } of await fakeCodexPids(pids)) {
      try { process.kill(pid, "SIGKILL"); } catch { }
    }
    await rm(root, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  });
  const home = join(root, "home");
  const bin = join(root, "bin");
  const log = join(root, "host-calls.tsv");
  for (const directory of [home, bin, join(root, "config"), join(root, "codex-home"), join(root, "dsh-home")]) {
    await mkdir(directory, { recursive: true });
  }
  if (WINDOWS) await writeFile(join(bin, "node.cmd"), windowsShim());
  else await symlink(process.execPath, join(bin, "node"));
  await writeHostCommands(bin, log, fakeCodex);
  const env = {
    HOME: home,
    XDG_CONFIG_HOME: join(root, "config"),
    CODEX_HOME: join(root, "codex-home"),
    DSH_HOME: join(root, "dsh-home"),
    PATH: bin,
    TMPDIR: tmpdir(),
    HABITUS_PLUGIN_STATE_DIR: join(root, "state"),
    FAKE_CODEX_LOG: log,
    FAKE_CODEX_PIDS: pids,
    ...windowsEnv(home),
  };
  return { root, home, bin, log, env, calls: () => recordedCalls(log), pids: () => fakeCodexPids(pids) };
}
