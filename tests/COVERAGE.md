# Habitus 新记忆链测试覆盖矩阵

本目录只针对当前 `Conversation -> MemoryJob -> Memory Editor -> MemoryTree -> Semantic(L0/L1) -> SearchService`
主链编写测试，不恢复任何旧记忆接口或旧测试资产。每项先以领域不变量为测试依据，再覆盖正向、拒绝、幂等、边界和组合场景。

## 用例有效性准入

- 每条用例必须对应当前源码中可到达的公开行为、领域不变量、耐久数据损坏风险或外部依赖故障；不存在的 Agent、CLI、HTTP/API、Skill 和旧记忆兼容能力不写测试。
- 参数化只用于有不同失效机理的等价类，例如 Python `bool` 冒充 `int`、数字字符串被宽松转换、`null` 绕过容量上限；不适用组合在参数生成时排除，不以运行时 `skip` 增加数量。
- 测试替身只隔离模型、时钟、锁竞争或故障注入。关键流程必须另有真实领域对象、真实文件存储或 Runtime 组装后的集成用例交叉验证。
- 不绕过领域构造器伪造生产路径不可能产生的数据对象来追求分支覆盖；防御分支只有在耐久损坏或外部输入确实可到达时才测试。
- 覆盖率用于发现未观察区域，不以行数或参数化实例数证明业务充分性。

| 业务模块 | 主要风险 | 用例位置 | 场景层次 |
| --- | --- | --- | --- |
| `foundation` | ID、规范 JSON、摘要不稳定 | `unit/foundation/` | 正向、非法类型、规范化 |
| `pre/conversation/messages` | 角色混淆、工具调用不闭合、序号错误 | `unit/pre/test_conversation_messages.py` | 正向、反向、工具组合 |
| `pre/conversation/summaries` | 摘要冒充原文、范围不连续、来源摘要不匹配 | `unit/pre/test_conversation_summaries.py` | Segment、Range、Archive 组合 |
| `Config` | 未知字段、宽松类型、跨域容量冲突、秘密进入 YAML | `unit/config/` | 文件、环境选择、跨模块组合 |
| `ModelClient` | 协议差异、重试越界、流式重放、JSON 有损修复 | `unit/model_client/` | Chat、结构化输出、Adapter |
| 通用快照与锁 | 读集不完整、锁丢失、临界区被重放 | `unit/infrastructure/test_snapshot_and_locks.py`, `test_sqlite_lock_store.py` | 缺失快照、容量、进程内/SQLite fencing、过期接管、损坏布局 |
| 耐久文件 | 路径逃逸、符号链接、半写文件 | `unit/infrastructure/test_durable_files.py` | 原子创建/替换、损坏与恢复 |
| Conversation Journal | 重放冲突、history 非连续、释放后序号回退 | `unit/conversation/test_journal.py` | append、seal、release、枚举 |
| Conversation 切段 | 拆断完整轮次或 tool_call/result、超大载荷长期保存 | `unit/conversation/test_retention.py` | afterTurn、flush、软硬阈值、降载 |
| Summary 与压缩 | 来源错配、范围重叠、过早清理、无限层级 | `unit/conversation/test_summary_and_compaction.py`, `test_summary_generation.py` | 真实结构化生成、完整原文上限、幂等、Range、Archive、清理 |
| 记忆 URI/树/文档 | 树外路径、旧协议、Schema/正文不一致、关系方向错误 | `unit/memory/` | 四类 L2、L0/L1、读写损坏、URI、旧目录启动即报错（`test_four_kinds_only.py`） |
| 候选 Schema | LLM 越权输出、page_id 重定向、工具知识无真实结果 | `unit/editor/test_candidates_and_page_ids.py` | 四类、严格字段、工具恢复 |
| 受控提取循环 | 检索不足仍继续、候选带病提交、无限再生成 | `unit/editor/test_extraction_*` | ReAct、审查、再生成、耗尽失败 |
| 节点变更与身份 | 同址覆盖、字段策略失真、误 MERGE/DELETE | `unit/editor/test_mutation_and_identity.py`, `test_identity_planner_rules.py` | CREATE/UPDATE/NOOP、同类合并、跨类/事件拒绝、整节点删除、PATCH/REPLACE |
| Links/Backlinks | 单边关系、删除未迁移、自环、显式 REMOVE 误用 | `unit/editor/test_relationships.py` | ADD/REMOVE、双向派生、MERGE 迁移、损坏拒绝 |
| 写入（裁定 111） | 写之前文件被改、写到一半停下、合并目标没写成就删来源、悬空与单边关联 | `integration/test_memory_commit_chain.py`, `unit/workflow/test_light_write.py`, `integration/test_memory_job_full_chain.py` | 锁内版本比对、固定写入顺序、中途失败不回滚可重做、关联跳过与修复 |
| L0/L1 目录概览 | 派生层混入权威字段、概览与树不一致 | `unit/semantic/` | 刷新、重建、增量、过滤、陈旧源 |
| 记忆检索 SearchService | Summary 抢占 Memory、kinds 截断关系、completed 占名额 | `unit/retrieval/` | 主召回、多查询失败、一跳非递归、关系损坏拒绝、充分性判断、条件后备 |
| Job | 跨会话乱序、租约 ABA、失败不挡后面、卡片已写完后崩溃 | `unit/workflow/`, `integration/test_memory_job_full_chain.py` | 顺序、lease、退避、自动重试期间挡后面、判失败后放行、STAGED 恢复、"卡片已写完"阶段续做、人工重试与放弃、原文按段到期释放与过期 Job 清理 |
| Worker/Runtime | 重复启动、无心跳执行、失败 Job 无运维入口、错误组装 | `unit/runtime/`, `integration/test_runtime_assembly.py` | Job Worker、LifecycleWorker、全局 lease、耐久游标、局部失败、共享依赖、Runtime 启停/重启/关闭 |
| 架构边界 | 旧 Evidence/Context 复活、领域反向依赖、双轨 Schema | `architecture/` | 源码静态约束 |
| 归约循环与「未观测」（裁定 121） | 合盖醒来空白没落树就换代、空白写到一半钉住视界、记号坏了卡住、同一段写两条 | `unit/physical_downstream/test_unwatched_rounds.py`, `unit/runtime/test_behavior_loop.py`, `unit/runtime/test_unwatched_gauge.py`, `unit/behavior/test_session_unwatched.py` | 三步先后与报错优先级、换代第四条、补完沿用盘上信封、欠着的那一段原样重写、记号只往前推、等下一轮两个钟 |
| 换代外面削掉以后留下的（裁定 122） | 走了退路看不见、卡住要等几眼才报、span 不到 OTel、队列一项的模型调用数错、清旧文件漏一样或一代没写成也清 | `unit/runtime/test_generation_trimmed.py` | 退路只记结局、卡住看到就报好了就消、span 交给假 backend、有无 backend 的调用数、四样清与不清、标记 v4 与旧版点名、配置未知字段 |
| 词表与选词（裁定 101） | 一个词进出在用算错、选词失败拖垮整轮、上下级混算 | `unit/word_pick/`, `unit/word_grow/`, `unit/hierarchy_downstream/` | 选词与重问、物理一支封口时选、转在用与退出、自己长的节点、上级对下级是"不知道" |
| 权重表（v3：Pure-L2 CCD + 6 桶尾生存） | 切段规则错、KKT 未收敛、和参考实现/独立牛顿解对不上、存储写回旧一代或坏文件/畸形 JSON 击穿回退、尾生存曲线受提醒冲刷或跨桶拨钟错 | `unit/scene/test_weights_rules.py`, `test_weights_update.py`, `test_weights_reference.py`, `test_weights_store.py`, `test_weights_day_progress.py`, `unit/runtime/test_generation_weights.py` | 严格因果切段、独立牛顿求解器与冻结集全词 KKT < 1e-4、手算 EB 尾生存与 60 天提醒不冲刷、DST 与非整除分桶、v3 编解码与溢出/嵌套回退 |
| 换代里的提醒表（v2 极简门禁 + 2 天反馈回放） | 算错日子、用了这一代刚写的表、晚到反馈丢冷却、配置变更误重写已结算日、反馈读盘 OSError 覆写旧记录、配置键错 | `unit/runtime/test_generation_gate.py`, `integration/test_gate_generation.py`, `unit/config/test_scene_gate_config.py`, `unit/scene/test_weights_gate_seam.py` | 第一代、平常一晚、补算三天、晚到反馈 2 天回放与防误重写、反馈 OSError 保护、七个键默认值类型取值、真盘 15 日与 30 训练日+末日/全量 mixed_ 矩阵接缝（全 72 晚由 `HABITUS_FULL_SEAM=1` 独立 CI 任务守护） |
| 极简门禁算法（G7 + P7a「负」独立冷却） | 四关次序错、同日未说抵消说错/负反馈、0 宽末段吞负反馈、调小 offset_cap 不夹紧、G7 事前达线与自然次数约束漏判、DST 回拨误判 | `unit/scene/test_weights_gate.py`, `test_weights_gate_reference.py` | 校准基准线三档、逐词软偏移升降与封顶、P7a 7 天独立冷却不被自然完成缩短、同日惩罚两遍隔离、0 宽未挂段负反馈、DST 回拨与随机字典往返 |
| 提醒表的纯函数和落盘（裁定 128） | 转换的某一栏取错、"说了"落错段或挂到一开段就结束的段、到线的那一刻另找一遍和账对不上、记录里线或接的表记错、loss 算错、读到坏文件不拒、清旧文件删了最晚一份读得出的、仓库自己切段算把握接到门禁上和参考算法对不上 | `unit/scene/test_gate_facts.py`, `test_gate_day.py`, `test_gate_store.py`, `test_weights_gate_seam.py` | 每一栏的来源、落段的各种边界与挂不上的三种、记录每一栏和账对得上、对不上的两个数、报告的每个数、编解码往返与坏文件、最晚一份的两种取法、清旧文件的两种盘面、两份对照的事实层与三种配置的链逐段逐晚相同 |
| 取走时他已经开口去做了（裁定 129） | 做了却照说对进线、动了状态或没占一次；答案被改成"不知道"；取走时刻拿来落段；"等于结束"判漏；没做、不知道的段被误判进这一格；报告的 `after_start`、`shifted` 数错 | `unit/scene/test_weights_gate.py`, `test_gate_facts.py`, `test_gate_day.py` | 新的一格与早上静默时的这一格、只认答案是做了、默认不带；取走早于 / 等于 / 晚于这一段的结束、没做的段取走再晚、不知道的段；每段交出落进来的到线时刻；`after_start`、`shifted` 每种和没有"说了"时都是 0 |
| "说了"的流水、出口按服务端的钟（裁定 129） | 取走过的给了别的会话；时限、清扫、租约拿宿主的钟算（宿主钟慢时零点后还取得到前一天的、钟快时租约被提前放掉）；先写流水再写取走记录（崩在中间会"记了说了、一次都没问"）；只在第一次取时写流水（崩过以后同一会话再取补不上）；续租、重取写第二行；坏行、半行、`day` 不对被当成说了或让整份读失败；晚上不读流水、补算几天读错了日子、没算的日子的行丢了不数；开关关着时也接了流水 | `unit/runtime/test_foresight_said.py`, `test_foresight_outlet.py`, `test_generation_gate.py`, `integration/test_runtime_assembly.py` | 往返、坏行另数、半行、`day` 不对、按天清、没有文件；第一次取一行、重取续租不加、别的会话租约内外都拿不到；宿主钟慢 / 快；写流水抛错后同一会话补上、别的会话拿不到；流水按请求那一天；落段与说了的那一格、补算三天、坏一行、没算的日子、同一天重做逐字节相同、没接流水交空的；组合根里出口与会话一支的提醒表一步同一个目录、开关关着不接 |
| 关系卡片与习惯卡片（裁定 113、116、123） | 卡片被计算读回、门槛混用、目录里认不得的条目被删 | `unit/runtime/test_relation_cards.py`, `unit/runtime/test_habit_cards.py`, `integration/test_weight_tables_and_relation_cards.py`, `architecture/test_dependency_boundaries.py::test_habit_cards_are_written_only_and_never_read_by_prediction` | 一个词一张、`card_min_segments`、在用 / 停用 / 删除、只做记录 |
| 换代各步（裁定 96、121、122、123） | 十步先后错、必须成的没成仍写标记、触发条件放早、报告漏段 | `unit/runtime/test_generation.py`, `test_generation_runner.py`, `test_generation_attempt.py`, `test_generation_health.py`, `test_generation_rewound.py`, `test_generation_report.py`, `integration/test_generation_ten_steps.py` | 触发四条、必须成与尽力而为、完成标记 v4、报告 v2 与 `unwatched`、卡住与日期回退、健康面 |
| 白天判、能说的写进出口（裁定 119、128、129） | 口的错连累这一轮、同一段记两次、线或状态取错了哪一份提醒表、缓存没跟着那一天换、和第二天晚上算的对不上；今天占了几次数错（被取走以后照写、挂着没取走的也数）、同一段说过又写、他做了或被取走以后不收回（不发空清单）、前一天晚到的一轮清掉今天的、静默的也写、话不是现成的提醒句、词删了还写、口另造一个出口；一天里说对说错静默恢复、取走时他已经开口去做、上午换代晚跑经真实组合根和手算对不上 | `unit/runtime/test_daytime_gate.py`, `test_daytime_events.py`, `test_daytime_log.py`, `test_daytime_wiring.py`, `integration/test_daytime_gate_generation.py`, `integration/test_said_day.py`, `integration/test_runtime_assembly.py` | 第一次到线落一行带判定、没有表用起步的线、只用早于那一天的、换代写出新的一份后换线、晚到的一轮用它那一天以前的、去重、什么时候装上口、文件形状 v2 与每种判定、v1 旧行读不出、对账数与 `other_gate`；判成说的一条每一栏、没被取走时同一个身份、被取走以后第 4 关收回、他做了收回、空清单照发、上限、静默、第 1 关、取不到提醒句、那一天不是今天、一天 2 次时同一段不重写与第 2 条的身份、重启以后照数流水、口和取口同一个出口、换代换了线 / 状态 / 权重表时没取走的跟着收回或出现、口出错的那一轮清单原样留着、挂着没取走的不占次数、别的事被取走不占这件事；造的一天逐刻核（场景①⑤）、真实组合根六天逐晚手算、场景⑦ |
| 提醒出口（方案 32、裁定 133） | 租约未过期时别的会话取得到、租约过期后未 asked 请求不释放或不复核当日上限、两个会话同时取到同一条、续租换了取走时刻 | `unit/runtime/test_foresight_outlet.py`, `unit/integrations/test_http_reminders.py`, `integration/test_generation_ten_steps.py` | 重写清单 / 3 档按时限取 / 租约 / 续租 / 时限后清扫、HTTP 契约、清单空时取回空 |
| Conversation 主链 | History 已发布但 Job 丢失，或 Job 重复 | `integration/test_conversation_to_job.py` | afterTurn、outbox、重放、flush |
| 完整 MemoryJob 主链 | 组件分别正确但写入顺序或续做边界错误 | `integration/test_memory_job_full_chain.py` | Summary/Editor 并行、摘要生成即落盘、写卡片、记"卡片已写完"、刷概览失败后不重新提取、Job 终态 |

## 主链验收顺序

1. 原始消息按角色和序号进入 `live.jsonl`。
2. 只在完整轮次边界封存不可变 History，先 STAGED、后 QUEUED。
3. 同一 Segment 独立生成过程 Summary 和长期记忆计划；任一失败不发布 L2。
4. 旧记忆读取、候选审查、字段计划、身份裁决和关系计划全部完成后才提交。
5. L2 内容与 Links/Backlinks 拿齐锁、核对版本后逐个原子写（没有多文件事务，裁定 111），随后刷新 L0/L1。
6. Memory 是检索主结果；只有 Memory 不足时，Summary 才作为单独的历史细节后备。
7. Job、Receipt、History、Summary 和 Transaction Journal 按安全门槛清理，不允许时间直接改变记忆业务语义。

## 外部系统验证边界

- 模型 Adapter 用 MockTransport/受控 Provider 覆盖协议与结构化语义，不消耗真实 API Key。
- 真实供应商连通性、配额、服务端索引最终一致时间属于独立 smoke/contract 环境，不伪装成离线单元测试。
- 当前仓库没有 Agent 执行入口、CLI 或 HTTP/API 入口，因此本测试集只覆盖 Runtime 暴露的记忆检索门面和 SearchService，不能宣称覆盖“用户请求 -> Agent -> 模型/工具 -> 返回”的 Agent 主链。
- 参数化展开数量只表示同一契约的输入等价类，不作为独立业务场景数量，也不作为测试充分性的判断标准。
