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

## 权重表、关系卡片、门禁与提醒表（裁定 116、125、127、128）

- 权重表：每个词一个逻辑回归，换代时用截至昨天的全部历史从头训练、整张重写（`scene/weights/`，纯算法），存 `<scene_root>/<lane>/weights/<lane>/<截止日>.json`（文件名是训练用到的最后一天，不是换代那天）；只认 `habitus.scene.weights/v2`（表里带这一代"今天过了多少"的边界，没有是 null），只许往后写或重写最晚一代，留最晚一代加 `lifecycle.fallback_generations` 代。白天的读者只有下面的"白天判"。
- 切段：一个词第一次自然发生那天，到第一次自然做完为止的段不要（被提醒才做的不算；段号、`done_before` 不重排）；别的词当"今天做过 X"按没并的每一条算，这个词自己、它的下级照旧用并好的一次。训练、切某一天、白天读三条路都经 `cut_word_day`。
- 被提醒才做的（裁定 130）：`lane_history` 收这一支每天每件事"说了"的（到线, 取走），由 `scene/weights/reminded.py` 现标——"说了"按到线时刻落段（和门禁同一份 `gate_facts.place_said`），落进的那一段被这个词自己直接的一次（并好的）结束、取走早于这一次开始，这一次就是，标在并好的那一次的第一条上；序列上的 `reminded` 不抄，`events_of`（白天）全是假。段上的事实 `Segment.reminded` 不看开关；开关 `scene.weights.learn_reminded`（默认真）只管这一段的答案：真"做了"、照常学，假"不知道"、不学。换代里 `LaneWeights`、`LaneGate` 两处用同一份读法（`runtime/said_days.py` 的 `read_said`）读"说了"的流水交进去：算权重表读序列里这一支有记录的每一天，提醒表只读这一代要算的那几天（某一天哪一次被标只看那一天的事和"说了"，`settle_day` 只切开始在那一天的那些次，标出的是同一批）；条件只在 `runtime/scene.py` 的 `foresight_wired`（预测层开着、会话一支），物理一支、预测层关着给空的。某一天整份读不了（不是"没有"；文件项或 `said/` 目录项是悬空链接、`said/` 不是目录都算）读法不抛、交出 `SaidDays.failed`：两步都把那一天按没有算、计数：算权重表表照训照写；提醒表要算的那一天"说了"按空的交给切段和 `settle_day`、照算照写，别的日子各读各的（那一天的线和状态照这样带到后面；记录写了之后的换代不回头重算，只有同一天重做昨天时整份重算）；读不出的行只计数。算权重表一步接了流水时报告多 `reminded`、`said.unreadable`、`said.failed_days`；提醒表一步的 `said` 一组有 `failed_days`（只数这一代要算的那几天）（裁定 130）。
- 今天过了多少（裁定 125）：三样信息"今天过了一半 / 四分之三 / 九成"，边界是截止日以前这一支全部没并的记录"做完的钟点"（原样最后所见、按它自己的日子）的分位，有事的日子不到 `day_progress_min_days` 个时没有；一段里到此为止各时刻钟点的最大值不低于边界就在这一刻新出现，不新开时刻，判断只在 `_DayCutter.see`。训练用这张表自己的边界标全部历史，事后算、白天读只从拿到的那张表取，不现算、不看开关。
- 上下级用语义树一步交出的概念集（`SceneMaterials.concepts`、`ConceptSet.above`），算权重表那一步不再读盘。
- 关系卡片 `relations/<lane>/<词的编号>.md`：表里自己做过至少一次的词各一张，只做记录，预测、语义树、归约的任何计算都不读它（架构测试守着）；每代照这一代的表整份对一遍，不在集合里的删。目录里不是 `<词的编号>.md` 文件的条目（子目录、别的后缀的文件）不读、不删、不报。
- 数值在 `scene.weights`（步子、遍数、分档、"今天过了多少"的开关、分位与至少几天、被提醒才做的段学不学 `learn_reminded`、卡片两边各列几样、卡片上出现过几段才列 `card_min_segments`）；并成一次的窗口用 `temporal.merge_window_seconds`。门禁的九个数在 `scene.gate`（自然做过几次才过第 1 关 `min_occurrences`、目标、线的起步与上下限、步子、连错几次进静默、连对几次恢复、一天最多说几次；名字和 `GateRules` 一一相同，组合根的 `gate_rules` 照抄）；门禁的门槛和卡片的门槛各管各的（裁定 123、128）。
- 提醒表（裁定 128，换代第 7 步 `gate`）：换代时从盘上最晚一份读得出的提醒表记录的后一天起到昨天，一天一天算：每一天用截止日早于它的最晚一张权重表（不是这一代刚写的那张）、`cut_day` 整天切段，经 `gate_facts` 转成门禁一段的事实，接上一晚的表（日子严格早于那一天的最晚一份，一份都没有用起步表）用 `settle_gate_day` 记账、走状态、挪线，`settle_day` 出一天的记录（当天每一段的账 + 当晚的表）；存 `<scene_root>/<lane>/gate/<lane>/<日子>.json`（`habitus.scene.gate/v1`，同一天重算整份盖掉）。没有能用的权重表的日子不算不写，线和状态原样带到下一天；有表但那天一件事都没有的照写空账。规矩按启动时的配置；"说了"由开了预测层的会话一支读那一天的流水交进去（见"预测层与提醒出口"；没接流水的交空的；切段用的事按要算的那几天的流水标出被提醒才做的），要算的那几天里读不出的行数进 `said.unreadable`、整份读不了的天数进 `said.failed_days`（那一天按没有"说了"照算），没有能用的权重表、整天不算的日子里流水的行数进 `said.no_table`，不回头补算。两支各一份、同一段代码。报告里只有数。留 `scene.generation_kept_days` 天，这一代写成以后清，盘上最晚一份读得出的不删。盘上旧的过线记录目录不读、不删、不迁移。
- 门禁（裁定 127、128、129）：`scene/weights/gate.py` 三个纯函数——白天 `doing_now` 判这个词是不是他正在做的（裁定 131）、`judge_open_segment` 用昨晚的表判一段还开着的段能不能说（按第 1 → 2 → 4 → 3 关查；白天判的口调它），晚上 `settle_gate_day` 拿当天每一段的事实（含"说了"，答案的"做了"含被提醒才做的：`gate_facts._fact` 见段上的事实 `Segment.reminded` 就给"做了"、不看开关，否则用 `Segment.answer`，裁定 130）按（词，段号）记账、走每件事的提醒 / 静默、一晚加完再夹一次挪线，返回新的表、不改传进来的。规矩、表、一段的事实在 `gate_model.py`，数从 `GateRules` 进（配置 `scene.gate`）；一开段就结束的段门禁看不到。晚上算由换代第 7 步每晚调；白天只读日子早于那一天的最晚一份读得出的提醒表记录当晚算完的那张表（线和状态；一份都没有用起步的表）。转换只在 `gate_facts`（切出来的段 + 那天的权重表 → 一段的事实；"说了"是（到线时刻，被取走的时刻），按到线时刻落到"开段不晚于它的最后一段"），一天怎么算和报告里的数在 `gate_day`，编码 `gate_document`、存储 `gate_store`。说了的段答案是做了、被取走的时刻不早于这一段的结束（他开始做的那一刻）时，`gate_facts` 给这一段的事实 `said_after_start`，门禁照"说了"记、占一次，结果不算、不进线、不动状态，答案照实记做了（裁定 129）；比两个时刻只在 `gate_facts`。报告的 `said` 一组是 `unplaced`、`mismatched`、`after_start`、`shifted`、`unreadable`、`failed_days`、`no_table`，一直出。
- 白天判（裁定 119、128、129、131）：会话 lane 每正常记下一轮（描述、选词、记成；重试成功、接着写完、通知轮、落「错误」、补救都不算），在 `_consume` 的 try 外面调一次"这一轮记下来了"的口（行为层的 `TurnRecorded`，只收普通值，含瞬态可选 `continued_token`，由 `SessionLane` 的构造器收进来；行为侧装会话一支时、预测层和语义树都开着才造 `runtime/daytime_gate.py` 的实现，物理一支没有；用的当地日历和两支语义树、换代是同一个对象）。口里：凡正常回调的轮次（词、「表外」「待定」「续话」「非事件」）全部进入 `_look` 刷新出口；若是「续话」且瞬态 `continued_token` 为本支真词且时间戳合法，先在查表早退前登记进程内短期活跃区间（按 UTC 窗口过期清理，判前按本轮同一份词表换算已删词到活着的上级词、并按概念集 `above` 映射含无独立概念下级在内的管辖上级，构造成 `ActiveSpan` 仅传给 `doing_now`，绝不混入 `open_segments`）；用盘上最晚一张权重表（截止日不早于开口那一刻的本地日子就不记，也不碰出口；有表可用时那一天的记录文件不存在就先建一个空的）；线和每件事的状态取日子早于那一天的最晚一份读得出的提醒表记录当晚算完的那张表，一份都没有用起步的表（`scene.gate.start`、全是提醒）；先读还没落树的判断（`WordedFromJudgements.worded`，判断存储 + 消费账本）、再读树（`SeriesReader.read_days`，不走缓存），按 `chain_digest` 去重，跳过、换算、认词和换代同一份代码；`open_segments` 取每个词还开着的那一段，每个时刻的把握和晚上同一个口（`gate_moments`），只拿这一段最后一个时刻交给 `first_reach`（此刻在线上才算到线，裁定 131；第 1 关不过的段 `judge_open_segment` 不给到线时刻，所以先找）；这个词自己或它的下级在那两天的事或短期续话活跃区间里有一条已开始（`started_at <= now`）且最后所见距此刻不超过 `foresight.doing_now_minutes`（默认 15 分钟，独立于历史合并窗口 `temporal.merge_window_seconds`）的（`gate.doing_now`，统一在 UTC 真实秒数上判，他正在做）这一轮不挂、不记；在线上、没在做就 `judge_open_segment` 判，"今天已经占了几次"是这一支"说了"的流水里那一天、这个词的行数（挂在出口里没被取走的不数）；这一段（那一天、词、段号）今天没记过就往 `<foresight_root>/<lane>/gate/<那一天>.jsonl` 加一行（`habitus.daytime_gate/v2`，带这一段第一次被看到此刻在线上那一轮的判定 `verdict`、用的权重表的截止日和提醒表记录的日子 `gate_day`；v1 的旧行读不出）。判成"说"、流水里没有一行落进这一段（到线时刻不早于开段）、词表里取得到这个活着的词的各出一条 `OpenOpportunity`（带开段时刻、到线时刻 `formed_at`、当日上限 `daily_limit`、话是现成的 `reminder_sentence`，时限是那一天结束，`level` 1），整份交 `publish_opportunities` 给组合根造的那一个出口按段锚定/分配稳定 `request_id`（裁定 133），一条都没有也发空的；口的钟换成本地日子不是那一天（前一天晚到的一轮）不发，口没跑的那一轮不发。外层 `asyncio.Lock` 排队，线程内 `_look` 加 `threading.RLock` 防止任务取消后两次线程重叠执行。权重表、概念集、提醒表一起缓存，记号除日期外纳入盘上全部权重表文件、早于当日的全部提醒表文件及概念集（含 `.vocabulary-version`）的 `(文件名, st_mtime_ns, st_size, st_ino)` 指纹（任一指纹读取异常即强制重读），同日重写或损坏回退改写后下一轮立刻重读。口出任何错只写日志，不连累这一轮（这一轮不发清单）。第二天"提醒表"一步按"落在晚上算的哪一段"（按白天看到的时刻）对账（纯函数在 `scene/weights/daytime.py`，不读 `verdict`；没有文件都是 0，有文件哪怕空的照算；"晚上到线"看那一段的 `reached_at`；白天用的提醒表和这一晚接的不一样的数进 `other_gate`），数只进这一步报告的 `daytime`；白天的文件不改写，这一代写成以后和提醒表记录一起按 `scene.generation_kept_days` 清（裁定 122）。白天读今天的事不标被提醒才做的（裁定 130）。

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
- 提醒出口（裁定 64、129、133）：`publish_opportunities` 按 `formed_at >= segment_started_at` 为白天判机会锚定/分配单调不复用 `request_id` 并按 `daily_limit`（含 30 分钟活跃租约预留）把关；`claim`（`POST /api/v1/reminders/claim`、`reminders_v1`）只写单事实源 `claims/<request_id>.json`，**不写 `SaidLine`**，按 2 档优先级发放（新未领请求优先，不足 `limit` 时回填本会话在途未 `asked` 请求）。`sweep` 过 `deadline` 立刻停发停开放，保留 24 小时补证窗，超窗后为未 `asked` 记录补写 `expired` 事件再清理。
- 转写实证展示与反馈闭环（裁定 133）：`BehaviorSessionConsumer.execute`、`abandon` 与 `session_salvager` 在 disabled / subagent 检查后、`SKIP_NO_TURNS` 前调 `outlet.observe_envelope`（协议解析在 `pre/conversation/question_evidence.py`，状态迁移在 `runtime/foresight_observe.py`），跨 6 宿主严格匹配提醒提问与单选固定选项（`现在就做 → 正`、`这次不用 → 负`、`知道了 → 中`、`已经做过了 → 已做`）。实证 `asked` 后经两步提交幂等投影至 `said/<day>.jsonl`（`habitus.said/v1`，`reached_at = formed_at`，新行 `claimed_at = asked_at`；`SaidLog.append` 查短写、`read` 按 `request_id` 去重）与 `feedback/<day>.jsonl`（`habitus.reminder_event/v1`，不清旧日）。
- 归约封口的 `reminded` 恒为假（`behavior/reduction/runner.py` 的 `_never_reminded`）；预测层开着时，组合根经 `runtime/session_lane.py` 的 `_OutletReminderFeedback` 接入 `SessionLane.reminders`（预测层关闭仍为 `NoReminders()`），支持逐题剔除 `without_answered`、会话作用域历史开放视图（`中` 保持开放、`正 / 负 / 已做` 关闭）、问前发言拦截与两段式暂存防崩盘漏反馈。被提醒才做的标记仍由换代在权重表层按 `said` 流水现算（裁定 130）。

## 观测

- 每代一个 span、每步一个子 span，模型队列每项一个 span；span 交给 `runtime/generation_trace.py` 的 `SpanSink`：开了 OTLP 时进 OTel，不落本地文件，模型队列一项调了几次模型由它折进 span 记录（裁定 122）。写指标与 INFO 日志；每代写报告文件（`generation_report_v2`；含换代时各类还欠几项；「未观测」`unwatched` 收开头落在上一份完成标记的那一天到昨天的段，没有上一份或标记读不了只收昨天，裁定 123；没写成的也写）。
- 清旧文件只在一处：这一代写成以后（`GenerationRunner._prune`）按 `scene.generation_kept_days` 清完成标记、每代报告、提醒表记录（最晚一份读得出的不删）、白天判的文件；"说了"的流水不清（裁定 130）；一代没写成不清。模型队列流水由队列自己清。
- 用户派生的文字只进本地报告，不进 span；span 属性只放计数、固定枚举与受控原因码。
- 健康面读：换代的最近结果、卡住的日子、日期回退、下一次重试时刻与最新完成标记；模型队列的循环存活、积压与跨过换代的欠账；对话模型的熔断（`model_chat`，唯一的模型能力；开着时写出给人看的原因）与长期记忆跳过的段；系统时区与配置时区的偏移。
