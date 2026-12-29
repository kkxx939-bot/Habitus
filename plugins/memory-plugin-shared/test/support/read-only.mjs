import { spawnSync } from "node:child_process";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, win32 } from "node:path";

function icacls(...args) {
  const executable = win32.join(process.env.SystemRoot || "C:\\Windows", "System32", "icacls.exe");
  const result = spawnSync(executable, args, { encoding: "utf8", windowsHide: true });
  if (result.error || result.status !== 0) {
    throw new Error(`icacls ${args.join(" ")} failed: ${result.error?.message || ""}${result.stdout}${result.stderr}`);
  }
}

export function denyWritesSync(path) {
  if (process.platform !== "win32") { chmodSync(path, 0o500); return; }
  icacls(path, "/deny", `${process.env.USERNAME}:(OI)(CI)(WD,AD,DE,DC)`, "/T", "/C");
}

export function allowWritesSync(path) {
  if (process.platform !== "win32") { chmodSync(path, 0o700); return; }
  icacls(path, "/remove:d", process.env.USERNAME, "/T", "/C");
}

let denialTakesEffect;

export function writeDenialTakesEffect() {
  if (denialTakesEffect !== undefined) return denialTakesEffect;
  const directory = mkdtempSync(join(tmpdir(), "habitus-deny-probe-"));
  denyWritesSync(directory);
  try {
    writeFileSync(join(directory, "probe"), "x");
    denialTakesEffect = false;
  } catch {
    denialTakesEffect = true;
  } finally {
    allowWritesSync(directory);
    rmSync(directory, { recursive: true, force: true });
  }
  return denialTakesEffect;
}

export const DENIAL_SKIP_REASON = "当前账号不受拒写限制（POSIX 的 root，或 Windows 上带备份/还原特权的管理员），造不出写失败";

