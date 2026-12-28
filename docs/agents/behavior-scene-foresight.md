# 行为侧、语义树、预测层

适用：改 `habitus/behavior/**`、`habitus/scene/**`、`habitus/foresight/**`、`habitus/series/**`、`habitus/temporal/**`、`habitus/conditions/**`、`habitus/runtime/generation*`、`habitus/runtime/scene*`、`habitus/runtime/foresight*`、`habitus/runtime/model_queue*`、`habitus/runtime/habit_cards.py`、`habitus/runtime/relation_cards.py`、`habitus/runtime/record_files.py`、`habitus/runtime/behavior_records.py`、`habitus/runtime/behavior_loop.py`、`habitus/runtime/session_lane.py`、`habitus/runtime/daytime_*`、`habitus/runtime/unsealed.py`、`habitus/runtime/dated_files.py` 时读。

设计以 `docs/rulings/README.md` 的编号裁定为准；下面只列不变量，细节（默认值、字段、步骤实现）以代码与 `habitus/config/example.yaml` 为准。

## 词表（裁定 101）

- 两条 lane 各一份固定的初始词表，加用户自己长的节点。
- 每条记录调一次模型选一个词：会话 lane 在融合里选、结果随判断存；物理 lane 在归约里选。
- 没有待定池、每晚新增、定期拆改和迁移。
- 节点转在用、退出、删除在换代里数，纯计数，不调模型。
- 词表文件（`kinds.state.json`、`kinds.md`）在这一支树外的 `behavior/<lane>/`，不是树上的节点。
- 会话 lane 选词的【最近的记录】（裁定 132）：每一轮现读这一轮开口那一天往前共 `kinds.recent_days` 天的记录（先读没落树的判断、再一天一天读树，按树上这几天全部事件的 `chain_digest` 去重，词不换算），按开口时刻对上 `<behavior_root>/session/pick_turns/<本地日子>.jsonl`（`habitus.pick_turn/v1`，每一轮选词时加一行：开口时刻、是哪场对话、他说的前 `kinds.said_stored_chars` 个字）取原话和对话，对不上的不列；小文件早于"日子 − `recent_days`"的整份删。读口、写口是 `picker.py` 里的 Protocol，实现在 `runtime/pick_records.py`，只有会话一支给。树或小文件某一天读不出跳过这一天、写日志计数，这一轮照常选词。【这场对话里之前的几轮】仍只在进程里。

## 范围与原料

- 行为层只跟踪一个主体；旁人的行为，乃至"旁人在场"，都不记。主体判断上指向旁人判断的关系直接剪掉。
- 判重（同一件事被看成两条）只在融合层做。归约的同地址加序号后缀只是保命阀并打 `original_name` 标记，下游只认标记、机械跳过计数，不做判重判断。
- 行为侧原料（观测、判断、作业）在归约发布后释放，生命周期由消费决定，不设保留期。

## 事件与空白（裁定 112）

- 每一支一个只看得到自己那支的视图 `BehaviorTree(树根, lane=支)`，全程同一个实例；"哪一支"进路径和地址，不进文档字段。
- 只增：只由归约经只增写入器原子新建（生产代码里只有归约的 runner 引用它，架构测试守着）；建立时间由外面给，版本恒为 1。
- 归约的 sweep 锁按支派生，脏日由归约直接记。
- 行为每天的模型概览已删；事件与空白的目录不生成 L0/L1，不参与冷热、不淘汰、不压缩。
- 浏览与提取时的三个只读动作、助手检索的清单都只认卡片目录（显式限定），卡片不连到事件。
- 行为侧关着时不建事件与空白两个目录；先开后关的原样留着、不读、不报错。

## 只做记录的习惯卡片（裁定 113）

习惯卡片 `habits/<lane>/<词的编号>.md`：

- 系统写、只做记录。不是长期记忆（不进四类枚举、不经提取、不参与冷热和淘汰、不调模型，助手的检索、浏览、提取时的只读动作都查不到）；也不是事件或空白（不进那两类枚举、不经只增写入器）。
- 预测、语义树、归约的任何计算都不读它们（架构测试守着）。
- 目录第一次写时才建：语义树没开就没有 `habits`。
- 树根布局里的 `reminders/<lane>/` 只剩目录名（盘上旧目录照样认得），没有代码写它；`relations/<lane>/` 是下面的关系卡片。
- 习惯卡片只由换代的"习惯卡片"一步写。每代对一遍时只认这一支写法规范的 `<词的编号>.md`，词表里没有了的删；目录里别的条目（子目录、别的后缀、不是编号的 `.md`、另一支的编号）不读、不删、不报（裁定 123）。

## 权重表、关系卡片、门禁与提醒表（v3 预测层 / v2 极简门禁）

- 权重表：每个词一个 Batch Pure-L2 循环坐标下降（CCD）逻辑回归（`l2=4.0`、`bias_l2=0.25`、`decay_gamma=0.93`、`ccd_sweeps=30`，停机同时要求 `max|Δ| < 1e-4` 且最大 KKT 残差 `< 1e-4`）加全段经验贝叶斯尾生存曲线（`O3_Seg2Surv`，第 1 段 `survival` 与第 2+ 段 `survival_repeat` 独立估计，默认 6 桶每桶 4 小时、`survival_beta=0.6`、`survival_prior_strength=5.0`、`survival_dirichlet_eps=0.05`，仅统计非被提醒的自然完成且活跃日衰减时钟排除被提醒段），换代时用截至昨天的全部历史从头训练、整张重写（`scene/weights/`，纯算法），存 `<scene_root>/<lane>/weights/<lane>/<截止日>.json`；只认 `habitus.scene.weights/v3`（旧版 v1/v2 跳过不迁移），只许往后写或重写最晚一代，留最晚一代加 `lifecycle.fallback_generations` 代（开预测层的会话一支至少留 `FEEDBACK_REPLAY_DAYS + 1 = 3` 代备用表以支撑 24h 补证回放）。白天的读者只有下面的"白天判"。
- 切段与特征：严格因果切段（`NoLeak_B`），剔除高维噪声特征「几号」与旧「今天过了」；一个词第一次自然发生那天，到第一次自然做完为止的段不要（被提醒才做的不算；段号、`done_before` 不重排）；别的词当"今天做过 X"按没并的每一条算，这个词自己、它的下级照旧用并好的一次。训练端关闭纯时钟拨钟（`advance_progress=False`），日间 `open_segments`/`read_moment` 与夜间 `cut_day` 在 `survival_beta > 0` 时开启时段桶拨钟（`advance_progress=True`，跨入严格更晚桶补记 `new=()` 时刻，跟踪当前桶而非高水位）。训练、切某一天、白天读三条路都经 `cut_word_day`。
- 被提醒才做的与显式反馈（裁定 130、P7a）：`lane_history` 收这一支每天每件事"说了"的（到线, 取走）与按 `request_id` 对齐的显式反馈，由 `scene/weights/reminded.py` 现标——"说了"按到线时刻落段（和门禁同一份 `gate_facts.place_said_indexed`），落进的那一段被这个词自己直接的一次（并好的）结束、取走早于这一次开始，这一次就是，标在并好的那一次的第一条上；有效显式「已做」段通过 `LaneHistory.excluded_segments` 屏蔽为训练侧 `UNKNOWN`（不污染门禁真实答案）。段上的事实 `Segment.reminded` 不看开关；开关 `scene.weights.learn_reminded`（默认真）只管训练段答案（自然尾生存曲线始终只统计非被提醒的自然完成，与开关严格无关）。换代里 `LaneWeights`、`LaneGate` 两处用同一份读法（`runtime/said_days.py` 的 `read_said`）读流水与反馈；`said` 或 `feedback` 任一读盘失败（非缺失）均计入 `said.failed_days`。
- 上下级用语义树一步交出的概念集（`SceneMaterials.concepts`、`ConceptSet.above`），算权重表那一步不再读盘。
- 关系卡片 `relations/<lane>/<词的编号>.md`：表里自己做过至少一次的词各一张，只做记录，预测、语义树、归约的任何计算都不读它（架构测试守着）；每代照这一代的表整份对一遍（未手改的存量旧版 `step/passes` 卡片经严格逐字节校验原地升级，手改或损坏的照旧报错中止），不在集合里的删。目录里不是 `<词的编号>.md` 文件的条目不读、不删、不报。
- 数值在 `scene.weights`（`l2`、`bias_l2`、`decay_gamma`、`ccd_sweeps`、`gap_bands`、`survival_buckets`、`survival_beta`、`survival_prior_strength`、`survival_dirichlet_eps`、`card_signals`、`card_min_segments`、`learn_reminded`）；并成一次的窗口用 `temporal.merge_window_seconds`。门禁的七个数在 `scene.gate`（`min_occurrences`、`target`、`ceiling`、`offset_step`、`offset_cap`、`reject_cooldown_days`、`daily_limit`；名字和 `GateRules` 一一相同，组合根的 `gate_rules` 照抄）；门禁门槛与卡片门槛各管各的。
- 提醒表（换代第 7 步 `gate`）：换代时从盘上最晚一份读得出的提醒表记录的后一天起到昨天，一天一天算（并在 24h 补证对应的 `FEEDBACK_REPLAY_DAYS = 2` 回望窗内检测晚到终结显式反馈，仅在确有反馈改变既有结算时按原表顺推重算并传播冷却，读盘失败的回放日保留旧记录不覆写）；每一天用截止日早于它的最晚一张权重表、`cut_day` 整天切段，经 `gate_facts` 转成门禁事实（含未挂段/0 宽末段的有效显式反馈），接上一晚的表用 `settle_gate_day` 记账并更新逐词软偏移与独立冷却，存 `<scene_root>/<lane>/gate/<lane>/<日子>.json`（`habitus.scene.gate/v2`，旧版 v1 自动跳过、从起步表重新开始）。报告里只有数；留 `scene.generation_kept_days` 天，最晚一份读得出的不删。
- 极简门禁（`G7_Fixed70_SoftOff` + P7a「负」独立冷却）：`scene/weights/gate.py` 三个纯函数——白天 `doing_now`、白天 `judge_open_segment`（1 自然次数 → 2 词级生效门槛 `min(ceiling, round(line + offset_w, 10))` → 4 当日上限 → 3 显式「负」冷却 `day <= muted_until`）、晚上 `settle_gate_day`。校准基准线由目标档位直接映射 `0.90 - target`（`0.15→0.75`、`0.20→0.70`、`0.25→0.65`），彻底移除全局单向棘轮与 `SILENT(2,2)` 状态机。晚上结算：显式撞车优先于一切（不算、不动状态）；有效 P7a「负」（含 0 宽末段未挂段）无条件抬高 `offset` 并写入独立 `muted_until = max(existing, day + reject_cooldown_days)`（自然完成绝不缩短冷却）；「已做」不算、不动状态；行为 `NOT_DONE`（满足第 1 关）抬高 `offset`；行为 `DONE`（满足第 1 关、未冷却、事前把握达基准线）回调 `offset`；未说自然 `DONE` 仅在当日无任何惩罚时回调昨晚遗留 `offset` 杜绝永久锁死。
- 白天判（裁定 119、128、129、131、133）：会话 lane 每正常记下一轮进入 `runtime/daytime_gate.py` 的 `_look` 刷新出口；若是「续话」且目标合法，先登记短期活跃区间（`<= 60s` 正向时钟抖动安全夹回 `seen_utc`）；读盘上最晚权重表与早于当日的最晚提醒表（无表用起步表：校准基准线、零偏移、无冷却）；切段只消费截至此刻（含 `<= 60s` 抖动）已完成事件，`doing_now` 同时夹回轻微抖动事件防刚做完即误提醒；同日按此刻真实本地时间经 `entry.confidence` 计算含全段尾生存的实时把握（跨午夜晚到旧轮保留 `last.at` 所在桶）并保留形成时刻 `last.at`；达该词生效门槛、未正在做时调 `judge_open_segment` 判定，首次落一行至 `<foresight_root>/<lane>/gate/<那一天>.jsonl`（`habitus.daytime_gate/v2`），判成"说"且本段未说过的交 `publish_opportunities` 按段锚定稳定 `request_id`，口的钟跨日时不覆写出口。外层 `asyncio.Lock` + 线程内 `threading.RLock`，文件指纹缓存失效，第二天提醒表步按段对账进 `daytime`。

## 按支装配（裁定 102）

- 语义树与预测层按 lane 各装一份：`<scene_root>/<lane>/`、`<foresight_root>/<lane>/`；锁、租约、完成标记、模型队列状态各支一份。
- 每支一个归约循环（带动这一支的换代，裁定 121）；模型队列 Worker 一个，每一轮依次做两支（会话在前）；一支的失败只算这一支的。
- 提醒的出口共用一个，传输状态按支存在 `<foresight_root>/<lane>/outlet/`（`open.json`、`claims/`、`sequences.json`），"说了"的流水按支在 `<foresight_root>/<lane>/said/`，只追加审计与反馈流水按支在 `<foresight_root>/<lane>/feedback/`（裁定 133）。

## 换代（裁定 96、97、99、101、113、116、122、128）

- 换代取代原来的夜线 Job Worker 与它的 Job 账；没有自己的 Worker，也没有换代租约，在这一支归约循环每一轮的第 ③ 步做（裁定 121）。
- "同一根同一天只换一次"由完成标记加 HTTP 服务的实例锁保证（当库用、自己在同一个根上起两个进程时没有这层保护）。进程起来第一次看换代时，先撤回上一次中途被杀剩下的重试项。
- 做今天这一代的条件（全部满足）：今天的完成标记还没有；当地今天不早于最晚一份完成标记的日子；定稿日从最早一天连续到昨天；没有开头早于今天、还没归约的空判断（所有种类，`runtime/unsealed.py` 的 `unreduced_gaps`；只在 `ready()` 里、前几条都过了以后查；`sealed_day()` 不查，裁定 121）。最近一眼看到定稿日不连续，`stuck` 就是卡住的那一天（健康面 `generation_stuck`），下一眼连续了就消；不数连着几眼（裁定 122）。
- 步骤顺序固定（10 步）：重读放假数据 → 重试收尾（不试，只推日子、丢弃、撤回；没收完不记降级）→ 读序列 → 数在用的词 → 语义树（同步词表 → 算复现；不封口、不建时间线、不检验关系、不写关系表）→ 算权重表 → 提醒表 → 关系卡片 → 习惯卡片 → 完成标记 `<scene_root>/<lane>/generation/<日期>.json`。序列里一条记录都没有时语义树、算权重表、提醒表、关系卡片四步都不跑；语义树没交出概念集时算权重表、提醒表降级；一天都没算成（盘上还没有截止日早于那几天的表，例如第一代）时提醒表跳过；这一代没有表时关系卡片跳过。
- 概念只有行为概念一种（每个在用的词一个）；日历情境概念不再生成，文件里没有 `situation` 键，带这个键的旧概念文件读到时报错、点出多了的字段。
- 换代里没有模型调用。
- 必须成的步：读序列、完成标记。没成就是今天没有这一代、不写标记，同一天按 `scene.generation_retry_*` 退避一直重试；退避只在进程里，重启后从头。
- 其余各步尽力而为：失败要报出、走退路（这一步的结局是 `degraded` 带原因，健康面 `generation_fallbacks` 读完成标记里的结局；不另记"退路几次"，裁定 122），这一代照常写完，同一天不重做。算权重表、提醒表、关系卡片、习惯卡片四步尽力而为、不在语义树写锁里。
- 锁被另一进程拿着是还没准备好：这一轮到此为止，不算失败、不退避。
- 完成标记存在，这一天就不再做；标记坏了明确报错，不当做过、也不当没做。
- 完成标记的形状是 `generation_mark_v4`（只有 `schema`、`day`、`finished_at`、`steps`、`problems`；序列截止日与词表版本在每代报告的 `inputs` 里，裁定 122）；旧版本的标记读到时报错并点名文件，不迁移。旧的夜线 Job 账与 `last_run.json` 不读、不迁移。
- 换代复用领域无关的锁、原子文件与退避原语，不复用 MemoryJob 本体。

## 模型队列（裁定 97、108、120）

- 调模型的活（出错重试就近试）在模型队列 Worker 里一项一项做；另有不调模型的一类：同步到的词表版本没记、又没有要写的概念时
  记下版本，在今天这一代完成之后才算欠着。只有这两类（`CATEGORIES == ("retry", "sync")`）。
- 物理一支没带选词结果的判断只在归约封口时选一次词；队列不提前替它选（裁定 120）。
- "还欠什么"每一轮从盘上现算，不记账。
- 换代在做时队列在两项之间停下。

## 归约循环与「未观测」（裁定 121）

- 每支一个归约循环（`runtime/behavior_loop.py`），每一轮固定三步：① 量空当（只有会话一支）→ ② 归约 → ③ 看一眼这一支的换代（语义树开着才有）。③ 只看 ① 有没有抛；② 抛错、锁被占、报了 bugs 都照样看。一轮结束统一定 `last_error`（① > ② > bugs）。③ 不放进归约 runner 的收尾；模型队列那条路的归约不量空当、不看换代。
- 量空当（`runtime/session_lane.py` 的 `UnwatchedGauge`；判法 `judge_unwatched` 与补完 `SessionUnwatchedRecorder.complete` 在 `behavior/fusion/lanes/session/unwatched.py`）：每轮先沿用盘上那份信封补完写到一半的「未观测」，再原样重写欠着的那一段，再读记号 `<behavior_root>/session/unwatched_mark.json`（只有 `watched_until`，只往前推；坏了或在一分钟以后报出、当没有），确知在看到的那一刻取记号、这个进程上一轮跑完的时刻、补完的结尾里最晚的；离此刻超过 `behavior.unwatched_tolerance_seconds` 就写成「未观测」空判断，由归约落树。第一次启动不写。物理一支不量、没有记号。
- 等下一轮分小段（≤30 秒），墙上的钟到点或单调钟满一个间隔，哪个先到算哪个。
- 那一拍、水位、预测根租约都删了；盘上旧的 `<foresight_root>/<lane>/tick_watermark.json` 不读、不迁移、不删。

## 预测层与提醒出口

- `foresight` 包只有错误类（`ForesightError`）：不碰 infrastructure、不读 `series.reader`、不触达 behavior（架构测试守着）。出口传输状态的读写在 `runtime/foresight_*`。预测层开关（`foresight.enabled`）现在只管提醒出口、白天判的口和换代接不接"说了"的流水与白天判的文件（算权重表、提醒表两步只看 `scene.enabled`，开关关着照算，只是不接流水、不标被提醒才做的）。
- 提醒出口（裁定 64、129、133）：`publish_opportunities` 按 `formed_at >= segment_started_at` 为白天判机会锚定/分配单调不复用 `request_id` 并按 `daily_limit`（含 30 分钟活跃租约预留）把关；`claim`（`POST /api/v1/reminders/claim`、`reminders_v1`）只写单事实源 `claims/<request_id>.json`，**不写 `SaidLine`**，按 3 档优先级发放（新未领请求优先 → 租约已过期的未 `asked` 请求次之并复核当日上限 → 不足 `limit` 时回填本会话在途未 `asked` 请求）。`sweep` 过 `deadline` 立刻停发停开放，保留 24 小时补证窗，超窗后为未 `asked` 记录补写 `expired` 事件再清理。
- 转写实证展示与反馈闭环（裁定 133）：`BehaviorSessionConsumer.execute`、`abandon` 与 `session_salvager` 在 disabled / subagent 检查后、`SKIP_NO_TURNS` 前调 `outlet.observe_envelope`（协议解析在 `pre/conversation/question_evidence.py`，状态迁移在 `runtime/foresight_observe.py`），跨 6 宿主严格匹配提醒提问与单选固定选项（`现在就做 → 正`、`这次不用 → 负`、`知道了 → 中`、`已经做过了 → 已做`）。实证 `asked` 后经两步提交幂等投影至 `said/<day>.jsonl`（`habitus.said/v1`，`reached_at = formed_at`，新行 `claimed_at = asked_at`；`SaidLog.append` 查短写、`read` 按 `request_id` 去重）与 `feedback/<day>.jsonl`（`habitus.reminder_event/v1`，不清旧日）。
- 归约封口的 `reminded` 恒为假（`behavior/reduction/runner.py` 的 `_never_reminded`）；预测层开着时，组合根经 `runtime/session_lane.py` 的 `_OutletReminderFeedback` 接入 `SessionLane.reminders`（预测层关闭仍为 `NoReminders()`），支持逐题剔除 `without_answered`、会话作用域历史开放视图（`中` 保持开放、`正 / 负 / 已做` 关闭）、问前发言拦截与两段式暂存防崩盘漏反馈。被提醒才做的标记仍由换代在权重表层按 `said` 流水现算（裁定 130）。

## 观测

- 每代一个 span、每步一个子 span，模型队列每项一个 span；span 交给 `runtime/generation_trace.py` 的 `SpanSink`：开了 OTLP 时进 OTel，不落本地文件，模型队列一项调了几次模型由它折进 span 记录（裁定 122）。写指标与 INFO 日志；每代写报告文件（`generation_report_v2`；含换代时各类还欠几项；「未观测」`unwatched` 收开头落在上一份完成标记的那一天到昨天的段，没有上一份或标记读不了只收昨天，裁定 123；没写成的也写）。
- 清旧文件只在一处：这一代写成以后（`GenerationRunner._prune`）按 `scene.generation_kept_days` 清完成标记、每代报告、提醒表记录（最晚一份读得出的不删）、白天判的文件；"说了"的流水不清（裁定 130）；一代没写成不清。模型队列流水由队列自己清。
- 用户派生的文字只进本地报告，不进 span；span 属性只放计数、固定枚举与受控原因码。
- 健康面读：换代的最近结果、卡住的日子、日期回退、下一次重试时刻与最新完成标记；模型队列的循环存活、积压与跨过换代的欠账；对话模型的熔断（`model_chat`，唯一的模型能力；开着时写出给人看的原因）与长期记忆跳过的段；系统时区与配置时区的偏移。
