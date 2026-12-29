import { appendFileSync } from "node:fs";

const [command, ...argv] = process.argv.slice(2);
appendFileSync(process.env.FAKE_CODEX_LOG, `${command}\t${process.env.HOME}\t${process.cwd()}\t${argv.join(" ")}\n`);
process.exitCode = 127;
