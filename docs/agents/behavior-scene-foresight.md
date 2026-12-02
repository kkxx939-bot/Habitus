# 行为侧、语义树、预测层

适用：改 `habitus/behavior/**`、`habitus/scene/**`、`habitus/foresight/**`、`habitus/series/**`、`habitus/temporal/**`、`habitus/conditions/**`、`habitus/runtime/generation*`、`habitus/runtime/scene*`、`habitus/runtime/foresight*`、`habitus/runtime/model_queue*`、`habitus/runtime/habit_cards.py`、`habitus/runtime/relation_cards.py`、`habitus/runtime/record_files.py`、`habitus/runtime/behavior_records.py`、`habitus/runtime/behavior_loop.py`、`habitus/runtime/session_lane.py`、`habitus/runtime/daytime_*`、`habitus/runtime/unsealed.py`、`habitus/runtime/dated_files.py` 时读。

设计以 `docs/rulings/README.md` 的编号裁定为准；下面只列不变量，细节（默认值、字段、步骤实现）以代码与 `habitus/config/example.yaml` 为准。

## 词表（裁定 101）

- 两条 lane 各一份固定的初始词表，加用户自己长的节点。
- 每条记录调一次模型选一个词：会话 lane 在融合里选、结果随判断存；物理 lane 在归约里选。
- 没有待定池、每晚新增、定期拆改和迁移。
- 节点转在用、退出、删除在换代里数，纯计数，不调模型。
- 词表文件（`kinds.state.json`、`kinds.md`）在这一支树外的 `behavior/<lane>/`，不是树上的节点。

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

## 权重表、昨天的过线、关系卡片与门禁（裁定 116、118、125、127、128）

- 权重表：每个词一个逻辑回归，换代时用截至昨天的全部历史从头训练、整张重写（`scene/weights/`，纯算法），存 `<scene_root>/<lane>/weights/<lane>/<截止日>.json`（文件名是训练用到的最后一天，不是换代那天）；只认 `habitus.scene.weights/v2`（表里带这一代"今天过了多少"的边界，没有是 null），只许往后写或重写最晚一代，留最晚一代加 `lifecycle.fallback_generations` 代。白天的读者只有下面的"白天实时记过线"。
- 切段：一个词第一次自然发生那天，到第一次自己做完为止的段不要（段号、`done_before` 不重排）；别的词当"今天做过 X"按没并的每一条算，这个词自己、它的下级照旧用并好的一次。训练、切某一天、白天读三条路都经 `cut_word_day`。
- 今天过了多少（裁定 125）：三样信息"今天过了一半 / 四分之三 / 九成"，边界是截止日以前这一支全部没并的记录"做完的钟点"（原样最后所见、按它自己的日子）的分位，有事的日子不到 `day_progress_min_days` 个时没有；一段里到此为止各时刻钟点的最大值不低于边界就在这一刻新出现，不新开时刻，判断只在 `_DayCutter.see`。训练用这张表自己的边界标全部历史，事后算、白天读只从拿到的那张表取，不现算、不看开关。
- 上下级用语义树一步交出的概念集（`SceneMaterials.concepts`、`ConceptSet.above`），算权重表那一步不再读盘。
- 关系卡片 `relations/<lane>/<词的编号>.md`：表里自己做过至少一次的词各一张，只做记录，预测、语义树、归约的任何计算都不读它（架构测试守着）；每代照这一代的表整份对一遍，不在集合里的删。目录里不是 `<词的编号>.md` 文件的条目（子目录、别的后缀的文件）不读、不删、不报。
- 数值在 `scene.weights`（步子、遍数、分档、"今天过了多少"的开关、分位与至少几天、卡片两边各列几样、卡片上出现过几段才列 `card_min_segments`、自然做过几次才算够多 `min_occurrences`、过线的线 `line`（现在只记不说）；两个门槛各管各的，裁定 123）；并成一次的窗口用 `temporal.merge_window_seconds`。
- 昨天的过线（裁定 118，事后算）：换代时从盘上最晚一份过线记录的后一天起到昨天，每一天用截止日早于它的最晚一张表（不是这一代刚写的那张）、`cut_day` 整天切段，记下表里有的词每一段第一次把握不低于 `scene.weights.line` 的那一刻、三类（一天刚开始 / 这个词刚做完 / 别的事做完推的）、答案、loss、自然做过够不够 `min_occurrences` 次；存 `<scene_root>/<lane>/crossings/<lane>/<日子>.json`（`habitus.scene.crossings/v1`，同一天重算整份盖掉，留 `scene.generation_kept_days` 天，这一代写成以后清，裁定 122）。没有能用的表的日子不算不写。报告里只有数。白天不碰，记录现在没有读者，不要给它加读的接口。
- 门禁（裁定 127，现在只有算法、没有调用方）：`scene/weights/gate.py` 两个纯函数——白天 `judge_open_segment` 用昨晚的表判一段还开着的段能不能说（按第 1 → 2 → 4 → 3 关查），晚上 `settle_gate_day` 拿当天每一段的事实（含"说了"，答案的"做了"含被提醒才做的，不是 `Segment.answer`）按（词，段号）记账、走每件事的提醒 / 静默、一晚加完再夹一次挪线，返回新的表、不改传进来的。规矩、表、一段的事实在 `gate_model.py`，数从 `GateRules` 进，还没有配置键；一开段就结束的段门禁看不到。换代里没有这一步、表还没有真的落盘、白天不判，固定的线 `line` 和过线记录照旧。一天的账和提醒表的落盘形状已经写好、还没接进换代（裁定 128）：转换只在 `gate_facts`（切出来的段 + 那天的权重表 → 一段的事实，"说了"按到线时刻落到"开段不晚于它的最后一段"），一天怎么算和报告里的数在 `gate_day`，编码 `gate_document`、存储 `gate_store`（`<scene_root>/<lane>/gate/<lane>/<日子>.json`，`habitus.scene.gate/v1`，清旧文件不删最晚一份读得出的）。
- 白天实时记过线（裁定 119，只记不说）：会话 lane 每正常记下一轮（描述、选词、记成；重试成功、接着写完、通知轮、落「错误」、补救都不算），在 `_consume` 的 try 外面调一次"这一轮记下来了"的口（行为层的 `TurnRecorded`，只收普通值，由 `SessionLane` 的构造器收进来；行为侧装会话一支时、预测层和语义树都开着才造 `runtime/daytime_crossings.py` 的实现，物理一支没有；用的当地日历和两支语义树、换代是同一个对象）。口里：选上的不是真的词什么都不做；用盘上最晚一张表（截止日不早于开口那一刻的本地日子就不记；有表可用时那一天的记录文件不存在就先建一个空的）；先读还没落树的判断（`WordedFromJudgements.worded`，判断存储 + 消费账本）、再读树（`SeriesReader.read_days`，不走缓存），按 `chain_digest` 去重，跳过、换算、认词和换代同一份代码；`open_segments` 取每个词还开着的那一段，`first_crossing` 找第一次过线；这一段（那一天、词、段号）今天没记过就往 `<foresight_root>/<lane>/crossings/<那一天>.jsonl` 加一行。口出任何错只写日志，不连累这一轮。第二天"昨天的过线"一步按"落在事后算的哪一段"对账（纯函数在 `scene/weights/daytime.py`；没有文件都是 0，有文件哪怕空的照算），数只进这一步报告的 `daytime`；白天的文件不改写，这一代写成以后和事后算的过线记录一起按 `scene.generation_kept_days` 清（裁定 122）。

## 按支装配（裁定 102）

- 语义树与预测层按 lane 各装一份：`<scene_root>/<lane>/`、`<foresight_root>/<lane>/`；锁、租约、完成标记、模型队列状态各支一份。
- 每支一个归约循环（带动这一支的换代，裁定 121）；模型队列 Worker 一个，每一轮依次做两支（会话在前）；一支的失败只算这一支的。
- 提醒的出口共用一个，传输状态按支存在 `<foresight_root>/<lane>/outlet/`（`open.json`、`claims/`）。

## 换代（裁定 96、97、99、101、113、116、118、122）

- 换代取代原来的夜线 Job Worker 与它的 Job 账；没有自己的 Worker，也没有换代租约，在这一支归约循环每一轮的第 ③ 步做（裁定 121）。
- "同一根同一天只换一次"由完成标记加 HTTP 服务的实例锁保证（当库用、自己在同一个根上起两个进程时没有这层保护）。进程起来第一次看换代时，先撤回上一次中途被杀剩下的重试项。
- 做今天这一代的条件（全部满足）：今天的完成标记还没有；当地今天不早于最晚一份完成标记的日子；定稿日从最早一天连续到昨天；没有开头早于今天、还没归约的空判断（所有种类，`runtime/unsealed.py` 的 `unreduced_gaps`；只在 `ready()` 里、前几条都过了以后查；`sealed_day()` 不查，裁定 121）。最近一眼看到定稿日不连续，`stuck` 就是卡住的那一天（健康面 `generation_stuck`），下一眼连续了就消；不数连着几眼（裁定 122）。
- 步骤顺序固定（10 步）：重读放假数据 → 重试收尾（不试，只推日子、丢弃、撤回；没收完不记降级）→ 读序列 → 数在用的词 → 语义树（同步词表 → 算复现；不封口、不建时间线、不检验关系、不写关系表）→ 算权重表 → 昨天的过线 → 关系卡片 → 习惯卡片 → 完成标记 `<scene_root>/<lane>/generation/<日期>.json`。序列里一条记录都没有时语义树、算权重表、昨天的过线、关系卡片四步都不跑；语义树没交出概念集时算权重表、昨天的过线降级；一天都没算成（盘上还没有截止日早于那几天的表，例如第一代）时昨天的过线跳过；这一代没有表时关系卡片跳过。
- 概念只有行为概念一种（每个在用的词一个）；日历情境概念不再生成，文件里没有 `situation` 键，带这个键的旧概念文件读到时报错、点出多了的字段。
- 换代里没有模型调用。
- 必须成的步：读序列、完成标记。没成就是今天没有这一代、不写标记，同一天按 `scene.generation_retry_*` 退避一直重试；退避只在进程里，重启后从头。
- 其余各步尽力而为：失败要报出、走退路（这一步的结局是 `degraded` 带原因，健康面 `generation_fallbacks` 读完成标记里的结局；不另记"退路几次"，裁定 122），这一代照常写完，同一天不重做。算权重表、昨天的过线、关系卡片、习惯卡片四步尽力而为、不在语义树写锁里。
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

- `foresight` 包只有错误类（`ForesightError`）：不碰 infrastructure、不读 `series.reader`、不触达 behavior（架构测试守着）。出口传输状态的读写在 `runtime/foresight_*`。预测层开关（`foresight.enabled`）现在只管提醒出口与白天记过线的口。
- 提醒出口只管传输：可取清单（`OpenRequest`，`publish` 整份重写这一支的清单）、清扫、带租约交给宿主（`POST /api/v1/reminders/claim`、特性名 `reminders_v1`、`Runtime.claim_reminders`）；租约与一次取几条是 `foresight.outlet_lease_minutes`、`outlet_claim_limit`。现在没有代码往出口里写，宿主来取得到空清单。
- 归约封口的 `reminded` 恒为假（`behavior/reduction/runner.py` 的 `_never_reminded`）；会话 lane 的提醒反馈用自带的 `NoReminders`。这两个口留在 behavior/ 里。

## 观测

- 每代一个 span、每步一个子 span，模型队列每项一个 span；span 交给 `runtime/generation_trace.py` 的 `SpanSink`：开了 OTLP 时进 OTel，不落本地文件，模型队列一项调了几次模型由它折进 span 记录（裁定 122）。写指标与 INFO 日志；每代写报告文件（`generation_report_v2`；含换代时各类还欠几项；「未观测」`unwatched` 收开头落在上一份完成标记的那一天到昨天的段，没有上一份或标记读不了只收昨天，裁定 123；没写成的也写）。
- 清旧文件只在一处：这一代写成以后（`GenerationRunner._prune`）按 `scene.generation_kept_days` 清完成标记、每代报告、过线记录、白天的过线记录；一代没写成不清。模型队列流水由队列自己清。
- 用户派生的文字只进本地报告，不进 span；span 属性只放计数、固定枚举与受控原因码。
- 健康面读：换代的最近结果、卡住的日子、日期回退、下一次重试时刻与最新完成标记；模型队列的循环存活、积压与跨过换代的欠账；对话模型的熔断（`model_chat`，唯一的模型能力；开着时写出给人看的原因）与长期记忆跳过的段；系统时区与配置时区的偏移。
