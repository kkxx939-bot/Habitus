import assert from "node:assert/strict";
import { homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import test from "node:test";

import { HARNESS_REGISTRY } from "../../harnesses.mjs";
import { fileEntryPath, patchFilePath } from "../../registrations.mjs";

const HOME = resolve(tmpdir(), "Users", "张三 李四");

test("host config entries resolve under a home directory with Chinese characters and spaces", () => {
  const env = { HOME };
  const opencode = fileEntryPath(HARNESS_REGISTRY.resolve("opencode"), env);
  assert.ok(opencode.startsWith(join(HOME, ".config", "opencode")), opencode);
  const pi = fileEntryPath(HARNESS_REGISTRY.resolve("pi"), env);
  assert.ok(pi.startsWith(join(HOME, ".pi")), pi);
  assert.equal(patchFilePath(HARNESS_REGISTRY.resolve("dsh"), env), join(HOME, ".dsh", "cordis.patch.yml"));
});

test("without HOME the host config entries fall back to the OS home directory", () => {
  const opencode = fileEntryPath(HARNESS_REGISTRY.resolve("opencode"), {});
  assert.ok(opencode.startsWith(join(homedir(), ".config")), opencode);
});
