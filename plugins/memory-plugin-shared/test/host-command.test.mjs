import assert from "node:assert/strict";
import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import { HOST_TIMEOUT_STATUS, killTree, resolveWindowsCommand, runHostCommand, windowsLaunch } from "../../host-command.mjs";

const existing = (...paths) => (path) => paths.includes(path);

test("a bare command is looked up PATH directory by directory, each in PATHEXT order", () => {
  const env = { PATH: "C:\\first;C:\\second", PATHEXT: ".COM;.EXE;.BAT;.CMD" };
  assert.deepEqual(
    resolveWindowsCommand("codex", env, existing("C:\\first\\codex.cmd", "C:\\second\\codex.exe")),
    { file: "C:\\first\\codex.cmd", batch: true },
  );
  assert.deepEqual(
    resolveWindowsCommand("codex", env, existing("C:\\first\\codex.cmd", "C:\\first\\codex.exe")),
    { file: "C:\\first\\codex.exe", batch: false },
  );
  assert.equal(resolveWindowsCommand("codex", env, existing()), null);
});

test("the environment is read the Windows way: Path in any case, quoted entries, a default PATHEXT", () => {
  const env = { Path: "\"C:\\Users\\张三 李四\\AppData\\Roaming\\npm\";C:\\other" };
  assert.deepEqual(
    resolveWindowsCommand("opencode", env, existing("C:\\Users\\张三 李四\\AppData\\Roaming\\npm\\opencode.cmd")),
    { file: "C:\\Users\\张三 李四\\AppData\\Roaming\\npm\\opencode.cmd", batch: true },
  );
});

test("only what CreateProcess or cmd.exe can start is picked, and an explicit extension or path is taken as given", () => {
  const env = { PATH: "C:\\bin", PATHEXT: ".JS;.EXE" };
  assert.equal(resolveWindowsCommand("pi", env, existing("C:\\bin\\pi.js")), null);
  assert.deepEqual(resolveWindowsCommand("pi", env, existing("C:\\bin\\pi.exe")), { file: "C:\\bin\\pi.exe", batch: false });
  assert.deepEqual(resolveWindowsCommand("pi.bat", env, existing("C:\\bin\\pi.bat")), { file: "C:\\bin\\pi.bat", batch: true });
  assert.deepEqual(
    resolveWindowsCommand("D:\\tools\\claude", env, existing("D:\\tools\\claude.exe", "C:\\bin\\claude.exe")),
    { file: "D:\\tools\\claude.exe", batch: false },
  );
});

test("an .exe starts directly; a batch file starts through cmd.exe with every argument quoted and escaped", () => {
  assert.deepEqual(
    windowsLaunch({ file: "C:\\bin\\claude.exe", batch: false }, ["plugin", "list"], "C:\\Windows\\System32\\cmd.exe"),
    { file: "C:\\bin\\claude.exe", args: ["plugin", "list"], verbatim: false },
  );
  const launch = windowsLaunch(
    { file: "C:\\Users\\张三 李四\\npm\\codex.cmd", batch: true },
    ["plugin", "marketplace", "add", "C:\\Users\\张三 李四\\m&p (1)\\", "100%"],
    "C:\\Windows\\System32\\cmd.exe",
  );
  assert.equal(launch.file, "C:\\Windows\\System32\\cmd.exe");
  assert.equal(launch.verbatim, true);
  assert.deepEqual(launch.args.slice(0, 3), ["/d", "/s", "/c"]);
  assert.equal(
    launch.args[3],
    "\"C:\\Users\\张三^ 李四\\npm\\codex.cmd ^\"plugin^\" ^\"marketplace^\" ^\"add^\" "
      + "^\"C:\\Users\\张三^ 李四\\m^&p^ ^(1^)\\\\^\" ^\"100^%^\"\"",
  );
});

test(
  "on Windows an npm-style .cmd host under a Chinese, spaced path is found and gets its arguments verbatim",
  { skip: process.platform !== "win32" && "只有 Windows 经 cmd.exe 起批处理" },
  async (t) => {
    const directory = await mkdtemp(join(tmpdir(), "habitus 宿主 命令-"));
    t.after(() => rm(directory, { recursive: true, force: true }));
    await writeFile(join(directory, "echohost.cmd"), "@\"%HABITUS_TEST_NODE%\" \"%~dp0echo.mjs\" %*\r\n");
    await writeFile(join(directory, "echo.mjs"), "process.stdout.write(JSON.stringify(process.argv.slice(2)));\n");
    await writeFile(join(directory, "slowhost.cmd"), "@\"%HABITUS_TEST_NODE%\" -e \"setTimeout(() => {}, 20000)\"\r\n");
    const env = { Path: directory, SystemRoot: process.env.SystemRoot, HABITUS_TEST_NODE: process.execPath };
    const args = ["plugin", "add", "C:\\Users\\张三 李四\\m&p (1)\\", "100%"];
    const result = runHostCommand("echohost", args, { encoding: "utf8", timeout: 10_000, env });
    assert.equal(result.error, undefined);
    assert.equal(result.status, 0, result.stderr);
    assert.deepEqual(JSON.parse(result.stdout), args);
    const started = Date.now();
    const slow = runHostCommand("slowhost", [], { encoding: "utf8", timeout: 1000, env });
    assert.equal(slow.status, HOST_TIMEOUT_STATUS);
    assert.ok(Date.now() - started < 8000, `took ${Date.now() - started} ms`);
    assert.equal(runHostCommand("nohost", [], { env }).error?.code, "ENOENT");
  },
);

test(
  "killing a process tree gives up waiting once the kill program itself hangs",
  { timeout: 10_000, skip: process.platform === "win32" && "用 sh 脚本冒充卡住的 taskkill，Windows 上起不了" },
  async (t) => {
    const directory = await mkdtemp(join(tmpdir(), "habitus-kill-tree-"));
    t.after(() => rm(directory, { recursive: true, force: true }));
    const stuck = join(directory, "stuck-taskkill");
    await writeFile(stuck, "#!/bin/sh\nexec sleep 30\n");
    await chmod(stuck, 0o755);
    const started = Date.now();
    killTree(12345, stuck, 200);
    assert.ok(Date.now() - started < 3000, `took ${Date.now() - started} ms`);
  },
);
