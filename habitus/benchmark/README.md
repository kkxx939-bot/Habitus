# Habitus Memory Benchmark

数据集驱动的长期记忆基准套件（开发工具，不随 wheel 发布，不是 pytest 测试集）。

- 公开 QA 默认使用 Top-10 与 4000 字符回答内容预算；超预算时整块跳过节点或摘要，不截断正文。
- `locomo` 与 `longmemeval` 默认使用 `public-lenient` 宽松评测口径，也可显式切换 `--judge-policy strict`。
- `habitus` 原生数据集使用 `strict` 评测口径。

```text
公开数据集完整 Sessions
        ↓
Habitus Conversation
        ↓
MemoryJob → Summary / Memory Editor → MemoryTree（4 类 L2 卡片 + L0/L1 概览）
        ↓
SearchService（目录挑选 + 完整 L2、双向关系与会话摘要回退）
        ↓
Answer Model → 独立 Judge → 分类准确率 / 检索行为 / 延迟 / Token 报告
```

## 支持的数据集

- `locomo`：读取官方 `locomo10.json`，保留 Session 顺序、角色、时间、QA category 与 evidence；默认排除 category 5，传 `--include-adversarial` 后纳入（提供 `answer` 时按该答案评分，仅提供 `adversarial_answer` 时按不可回答/拒答口径评分，不把干扰答案当正确答案）。
- `longmemeval`：读取官方 LongMemEval JSON，保留每道题的 haystack sessions、session dates、question type、question date 与参考答案。
- `habitus`：原生协议，用于真实 `prompt/completion/tool_call/tool_result` 会话与 QA。

仓库不复制第三方数据集；命令直接读取用户本地准备的官方 JSON。

## 常用命令

### 1. 检查数据集与场景覆盖

```bash
python -m habitus.benchmark inspect --dataset locomo --input /path/to/locomo10.json
python -m habitus.benchmark coverage --dataset habitus --input /path/to/native.json --strict
```

### 2. 运行基准评测

需先准备好已填入真实模型地址与模型名的配置文件（云端模型需填对应密钥，本机免密模型可省略；例如通过 `habitus-server init` 生成并完善 `~/.habitus/config.yaml`）：

```bash
python -m habitus.benchmark run \
  --dataset locomo \
  --input /path/to/locomo10.json \
  --config ~/.habitus/config.yaml \
  --output /path/to/output \
  --work /path/to/isolated-work \
  --top-k 10 \
  --max-answer-context-chars 4000 \
  --question-concurrency 8
```

每个样本使用独立的本地 Storage Root，输出 `run.json`、`ingest.jsonl`、`answers.jsonl`、`summary.json`、`summary.md`；传 `--resume` 时，空目录可直接启动，若已有输出则要求存在且匹配当前运行身份的 `run.json` 清单才可续跑。

### 3. 独立 Judge 与报告汇总

```bash
python -m habitus.benchmark judge \
  --dataset locomo \
  --input /path/to/locomo10.json \
  --answers /path/to/output/answers.jsonl \
  --config /path/to/judge-config.yaml \
  --output /path/to/output/judge.jsonl \
  --judge-policy dataset-default \
  --concurrency 16

python -m habitus.benchmark report \
  --answers /path/to/output/answers.jsonl \
  --judge /path/to/output/judge.jsonl \
  --ingest /path/to/output/ingest.jsonl \
  --output /path/to/output
```

`--judge-policy dataset-default` 对 `locomo` / `longmemeval` 解析为 `public-lenient`，对 `habitus` 解析为 `strict`，并写入相邻的 `judge.jsonl.manifest.json`。

### 4. 性能、生命周期与边界压测

支持子命令 `load`、`lifecycle`、`boundary-plan`、`boundary-runtime`、`boundary-http`、`boundary-lifecycle`、`boundary-aggregate`，详见 `python -m habitus.benchmark --help`。
