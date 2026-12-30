# 预测与提醒算法详解

[English](prediction-algorithm.md) | 中文 · [← 架构](architecture.zh-CN.md) · [← README](../README.zh-CN.md)

本文档基于 Habitus 当前源码，完整说明行为预测与提醒系统的数学模型、因果切段规则、提醒门禁、出口投递与反馈归因闭环。算法以本地统计建模为核心：上游由对话模型完成每轮语义描述与选词，下游的每日换代、权重训练、概率推理与门禁结算**全程零 LLM 调用**，全部可确定性回放。

> 一句话概括：Habitus 从用户历史行为序列中学习每个行为词发生的条件与日内时间分布，在每轮会话记录完成后实时评估当前开放段的发生概率，通过独立提醒门禁控制打扰，再依据会话转写中的真实展示与用户回应完成夜间归因与自适应调整。

---

## 1. 问题定义与总体架构

### 1.1 系统在预测什么

Habitus 为每个行为词 $w$ 独立回答一个问题：

> 在已知此前历史行为、当日日历以及截至当前时刻 $t$ 本段内已发生事件的前提下，用户在今天剩余的**当前行为段**里，还会不会直接做出行为 $w$？

预测的基本粒度是 **行为词 × 本地日期 × 段号 × 时刻**。同一行为允许一天发生多次：当天第 1 次发生与第 2 次及以后的重复发生共享逻辑回归特征权重，但分别维护独立的日内时间尾生存曲线。

### 1.2 三条能力边界

1. **只面向规律行为**：系统没有为一次性任务的截止日期、临时待办或口头承诺单独建模；缺乏重复历史的行为会自然受历史次数门槛和概率门槛约束。
2. **空白不算“没做”**：机器休眠、关机或本地服务未运行期间记为观测空白（`gaps/`）；被空白完全覆盖的未完成段记为 `UNKNOWN`（不知道），绝不作为负样本惩罚模型。
3. **提醒归因隔离**：被提醒后才完成的行为会单独标记，与用户的自然习惯分开统计，避免系统把自身提醒的效果误判为用户的自然频率或自然时段。

### 1.3 端到端数据流

```mermaid
flowchart TD
  T["会话转写"] --> D["会话 lane：描述与选词"]
  D --> R["归约：事件 occurrences 与空白 gaps"]
  R --> G["每日离线换代（10 步 · 0 LLM）"]
  G --> W[("权重表 v3<br/>Pure-L2 CCD + 6 桶尾生存")]
  G --> M[("提醒表 v2<br/>校准基准线 + 逐词软偏移/冷却")]

  D -->|"每轮正常记录后"| DAY["白天实时评估 DaytimeGate"]
  W --> DAY
  M --> DAY
  DAY --> GATE["正在做检查 doing_now + 四关门禁"]
  GATE -->|"通过且本段未说过"| OUT["提醒出口 ReminderOutlet"]
  OUT -->|"宿主领取与 30 分钟租约"| HOST["编程 agent 先办主任务再轻问"]
  HOST -->|"转写实证展示与作答"| EV["asked → said 流水 · responded 审计流水"]
  EV -->|"24h 补证 + 2 天回放 + 被提醒归因"| G
```

### 1.4 为什么要把评分、门禁与出口分离

系统刻意把“预测”拆成三层独立决策：

| 层次 | 回答的问题 | 核心实现 |
|---|---|---|
| **概率模型（权重表 v3）** | 行为 $w$ 在当前段剩余时间里有多大概率发生？ | `habitus/scene/weights/training.py`、`model.py`、`progress.py` |
| **提醒门禁（提醒表 v2）** | 即使概率高，此刻是否值得打扰用户？ | `habitus/scene/weights/gate.py`、`gate_model.py`、`gate_day.py` |
| **提醒出口（投递与实证）** | 交给哪个活跃会话、如何确认真的问出并收集反馈？ | `habitus/runtime/foresight_outlet.py`、`foresight_feedback.py`、`foresight_observe.py` |

这种分离带来三个工程性质：
- 用户选择「这次不用」时，只需要抬高该词的提醒门槛并进入冷却期，不需要扭曲其真实发生概率。
- 权重训练、概率推理与门禁结算全部是纯函数与确定性状态机，可脱离模型逐日回放。
- 机会发布（`published`）、会话领取（`claimed`）、转写实证问出（`asked`）、用户回应（`responded`）与过期（`expired`）逐环节留痕，避免“领了没问却算说过”。

### 1.5 每日离线换代与存储布局

当今天尚未写入完成标记、日期未回退、截至昨天连续定稿且没有早于今天的未归约空判断时，归约循环自动触发每日换代（无固定凌晨钟点，全程 0 LLM），按顺序执行 10 步（`habitus/runtime/generation_steps.py`）：

1. `calendar`：刷新本地节假日/工作日历；
2. `retry`：推进重试账截止日到昨天（不调模型）；
3. `series`：读取截至今天零点以前的行为事件与观测空白（**必须成功**）；
4. `active`：按历史统计词表在用/退出/删除状态；
5. `scene`：同步行为概念（上下级关系）与复现材料；
6. `weights`：用截至昨天的全部历史从头重训权重表（`habitus.scene.weights/v3`）；
7. `gate`：补算或回放提醒表（`habitus.scene.gate/v2`），并与白天判日志对账；
8. `relation_cards`：生成人类可读的关系卡片（只做记录，预测不读）；
9. `habits`：生成人类可读的习惯卡片（只做记录，预测不读）；
10. `mark`：写入换代完成标记（**必须成功**）。

配置开关呈三层递进依赖：`behavior.primary_subject` 非空（开启行为侧）→ `scene.enabled: true`（开启语义树、权重表与提醒表离线计算）→ `foresight.enabled: true`（开启会话支白天判、提醒出口、`said` 与 `feedback` 流水）。主要状态落盘路径如下：

```text
<scene_root>/<lane>/weights/<lane>/<cutoff-day>.json     # 权重表 v3（habitus.scene.weights/v3）
<scene_root>/<lane>/gate/<lane>/<settled-day>.json       # 提醒表 v2（habitus.scene.gate/v2，含当日账与当晚表）
<foresight_root>/<lane>/gate/<day>.jsonl                 # 白天判到线日志（habitus.daytime_gate/v2）
<foresight_root>/<lane>/said/<day>.jsonl                 # 经转写实证问出的「说了」流水（habitus.said/v1）
<foresight_root>/<lane>/feedback/<day>.jsonl             # 全生命周期审计流水（habitus.reminder_event/v1）
<foresight_root>/<lane>/outlet/                          # 可取清单、取走租约与序列水位
```

---

## 2. 输入建模与严格因果切段

### 2.1 事件合并与观测空白

原始记录在进入切段前先经两步整理（`habitus/scene/weights/moments.py`、`habitus/temporal/merge.py`）：

1. **同词链式合并**：同一个行为词的记录按真实 UTC 开始时刻排序，相邻两条满足

   $$
   t_i^{\text{start}} - t_{i-1}^{\text{start}} \le 2700\text{ 秒}
   $$

   即并入同一次 `Occurrence`（配置键 `temporal.merge_window_minutes: 45`，派生 `2700` 秒）。因为是相邻比较，例如 `09:00`、`09:40`、`10:20` 三条记录会链式合并为一次。合并后取首条的 `started_at`、`day` 与 `reminded`，取全部成员中最大的 UTC `last_seen`，合并去重 `parents`，同时保留原始 `members`。未归类事件（`word = None`）不做合并。
2. **观测空白**：序列层把 `UNREADABLE`（没读懂）、`ERROR`（处理错误）与 `UNOBSERVED`（未观测）中经恢复证据消解后仍成立的时段统一转为 `Unseen(started_at, ended_at)`。会话支的未观测检测容差为 `behavior.unwatched_tolerance_seconds = 1800` 秒（30 分钟，严格超过才记空白）。

> 注意区分两个窗口：`temporal.merge_window_minutes = 45` 用于历史事件的扎堆合并；`foresight.doing_now_minutes = 15` 仅用于白天提醒前的防打扰检查，二者相互独立。

### 2.2 上下级词的非对称语义

行为词表最多三层（如「写文档 → 写周报」），在用概念的祖先关系通过 `parents` 挂在事件上。预测上级词 $w$ 时：

- **直接发生 $w$**：使用合并后的一次事件，结束当前段，标记为已完成；
- **发生 $w$ 的下级词**：同样使用合并后的一次事件结束 $w$ 的当前段，但该段答案记为 `UNKNOWN`（不充当 $w$ 自身的 `DONE` 正样本，不增加 $w$ 的 `natural_count`、不建立 `first_natural` 或 `last_day`，只计入 `usual_per_day` 每日次数统计）；
- **发生其他无关词**：展开其原始 `members`，用于构造段内的 `TODAY_DID` 上下文信号。

### 2.3 严格因果切段规则

为确保“模型在任意时刻 $t$ 只使用 $t$ 之前确实已经发生的事实”，系统按如下规则把每个词的一天切成若干个连续行为段：

```text
08:00       09:00  09:20       14:00  14:10       18:00
  │            │─────│            │─────│            │
当天首事件     第一次 w           第二次 w          当天末观测
  ├── 第 1 段 ──┤     ├── 第 2 段 ──┤     ├── 第 3 段 ──┤
      DONE               DONE             NOT_DONE
```

设当天事件链最早开始时刻为 $t_{\text{day\_start}}$，最大最后所见时刻为 $t_{\text{day\_end}}$，按时间排序的目标事件（$w$ 本身或其下级）为 $(a_1, l_1), \dots, (a_K, l_K)$，其中 $a_j$ 为 `started_at`、$l_j$ 为 `last_seen`：

- 第 1 段起点 $u_1 = t_{\text{day\_start}}$；
- 第 $j$ 段的结束时刻取目标事件的**开始时刻**：

  $$
  e_j = a_j
  $$

- 下一段起点由本次目标的结束可见时刻推进，但绝不越过下一个目标的开始时刻，也绝不向前回退：

  $$
  u_{j+1} = \max\Big(u_j,\; \min(l_j, a_{j+1})\Big)
  $$

  （当 $j = K$ 时无 $a_{K+1}$，内部直接取 $l_K$）；
- 末段（第 $K+1$ 段）在离线结算时结束于 $t_{\text{day\_end}}$，在白天实时评估时保持开放（`ended_at = None`、`answer = None`）。允许出现 $u_j = e_j$ 的零宽段。

**防未来泄漏与跨段隔离**：
- 非末段只收集完成时刻 $t_{\text{finish}} \in [u_j, e_j)$ 的非目标事件，末段收集 $[u_j, e_j]$；
- 只有开始时刻满足 $t_{\text{start}} \ge u_j$ 的非目标事件才允许注入 `TODAY_DID` 信号；跨段陈旧事件（上一阶段开始、落在本段才结束）绝不注入新段特征，仅在启用推理拨钟时推进时钟。
- **首自然日截断**：若某词此前从未自然发生过（`first_natural is None`），则跳过它尚未自然发生的日期；在它首次自然发生的那一天，丢弃从当天开头直到（含）该次首次自然发生为止的全部段，只保留其后的段（保留原段号与 `done_before`），防止模型在从未见过该词时被强行当作正/负样本。

### 2.4 七类信号特征

当前源码实际启用 **7 类离散二值信号**（`habitus/scene/weights/moments.py`），并在训练时显式剔除历史高维/粗时钟特征 `_DROPPED_KINDS = {"几号", "今天过了"}`（日内时间作用改由尾生存曲线承担）：

| 信号类别 | 出现时机 | 含义与取值 |
|---|---|---|
| `自己昨天做过` | 第 1 段开段 | 昨天直接发生过该词 |
| `自己前2–7天做过` | 第 1 段开段 | 前 2 至 7 天内至少直接发生过一次 |
| `自己离上次` | 第 1 段开段 | 距上次直接发生日的间隔分档（由 `scene.weights.gap_bands` 控制） |
| `周几` | 第 1 段开段 | 当地日期的星期一至星期日 |
| `日型` | 第 1 段开段 | 当地日历可给出日型（如工作日/休息日/节假日）时加入 |
| `自己今天做过` | 第 2+ 段开段 | 比较已做次数 `done_before` 与历史中位数 `usual_per_day`：`还没到平时`（`<`）或 `已经到了平时`（`>=`） |
| `今天做过` | 段内逐刻累计 | 本段内已完成的其他行为词（`("今天做过", other_word)`），同一段内去重累计 |

`自己离上次` 的默认分档 `gap_bands = [1, 8, 17, 33]` 映射为 5 个有限间隔档位加 1 个无历史状态：`昨天`（1 天）、`2–8 天`、`9–17 天`、`18–33 天`、`更久`（$\ge 34$ 天）以及 `从没做过`。

### 2.5 段答案判定与空白覆盖

每个已关闭的段被赋予三值答案 `Answer`：

| 场景 | 段答案 |
|---|---|
| 目标词直接自然完成 | `DONE` |
| 目标词被提醒后完成，且 `learn_reminded = true` | `DONE` |
| 目标词被提醒后完成，且 `learn_reminded = false` | `UNKNOWN` |
| 目标词的下级词完成 | `UNKNOWN` |
| 末段在可观测时间内未完成 | `NOT_DONE` |
| 正长度末段被观测空白（`Unseen` 并集）完全覆盖 | `UNKNOWN` |
| 该 `(day, word, segment_number)` 命中有效「已做」反馈（`excluded_segments`） | `UNKNOWN` |

对于正长度末段 $[u, e]$（长度 $L = e - u > 0$），系统将所有重叠的 `Unseen` 区间裁剪至 $[u, e]$ 并求并集总时长 $U$：

$$
y_s = \begin{cases}
\text{NOT\_DONE}, & L > U \\
\text{UNKNOWN}, & L = U
\end{cases}
$$

当末段为零宽（$L = 0$）时，`_unfinished_answer()` 因无正长度交集返回 `NOT_DONE`（若命中「已做」反馈则仍会被屏蔽为 `UNKNOWN`），夜间门禁再将其统一归入 `NEVER_OPEN`（开段就结束），不参与常规打分与惩罚。

---

## 3. 概率模型：Batch Pure-L2 CCD + 6 桶经验贝叶斯尾生存

预测模块（`habitus.scene.weights/v3`）由**全历史重训的逐词逻辑回归**与**分层经验贝叶斯日内尾生存曲线**两部分组成。每天换代用截至昨天的全部历史从头求解，避免在线随机梯度更新带来的顺序敏感与漂移。

### 3.1 活跃日指数衰减与样本权重

对每个行为词 $w$，筛选 `answer ∈ {DONE, NOT_DONE}` 且时刻非空的全部段作为训练集。将这些段所属的本地日期去重排序，记日期 $d$ 的排名为 $r(d) \in \{0, 1, \dots, r_{\max}\}$。段 $s$ 的活跃日衰减权重为：

$$
a_s = \gamma^{r_{\max} - r(d_s)}, \qquad \gamma = 0.93
$$

段 $s$ 内若包含 $M_s$ 个时刻，则每个时刻 $m \in \{1, \dots, M_s\}$ 的样本权重均分为：

$$
q_{s,m} = \frac{a_s}{M_s}
$$

设计要点：
- **按活跃日而非自然日衰减**：用户休假两周不工作不会把休假前的行为规律白白衰减掉；
- **按 $1/M_s$ 均分**：同一段里发生再多无关对话（时刻多），也不会放大该段在目标函数中的总权重。

### 3.2 严格凸目标函数、梯度推导与 CCD 求解器

设时刻 $(s, m)$ 的累计在场特征向量为 $x_{s,m} \in \{0, 1\}^D$，标签 $y_s \in \{0, 1\}$（`DONE` 为 1，`NOT_DONE` 为 0），线性预测量 $z_{s,m} = b + w^\top x_{s,m}$，预测概率 $p_{s,m} = \sigma(z_{s,m}) = \frac{1}{1 + e^{-z_{s,m}}}$。每个词独立求解纯 L2 正则化加权逻辑回归（`habitus/scene/weights/training.py`）：

$$
\min_{b, w} \; J(b, w) = \sum_{s} \frac{\gamma^{r_{\max} - r(d_s)}}{M_s} \sum_{m=1}^{M_s} \Big[\ln\big(1 + e^{z_{s,m}}\big) - y_s z_{s,m}\Big] + \frac{\lambda_b}{2} b^2 + \frac{\lambda}{2} \|w\|_2^2
$$

**这就是标准的加权二元交叉熵损失（Binary Cross-Entropy / Log-Loss）+ L2 正则化**。每一项对数损失与常见的概率写法完全恒等：

$$
\ell(z_{s,m}, y_s) = \ln\big(1 + e^{z_{s,m}}\big) - y_s z_{s,m} \;\equiv\; -\Big[y_s \ln p_{s,m} + (1 - y_s)\ln\big(1 - p_{s,m}\big)\Big]
$$

正样本（`DONE`）与负样本（`NOT_DONE`）在损失函数中**严格对称**，刻意不加入不对称误报权重或 focal loss，避免把打扰惩罚揉进发生倾向估计；打扰控制与拒绝惩罚完全交由独立门禁层（第 4 节）处理。默认正则系数为 $\lambda = 4.0$（`l2`）、$\lambda_b = 0.25$（`bias_l2`）。由于偏置与所有权重均带严格正的 L2 正则项，$J(b, w)$ 严格凸，存在唯一全局最优解。**注意：训练目标不含尾生存项（尾生存曲线独立估计并在推理时以 $+\beta \ln R$ 进入 logit），默认 `learn_reminded = true` 也会纳入被提醒完成段，因此最终输出的 $P$ 是融合了日内时间衰减的预测概率估计，而非数学上严格校准的自然概率；门禁层的惩罚也不会向 $(b, w)$ 反向传播梯度。**

**梯度求导与坐标牛顿更新（非多层反向传播 / 非在线 SGD）**：
因为 $z_i = b + \sum_j w_j x_{i,j}$ 是单层线性模型（无隐藏层），Habitus 不构建神经网络反向传播计算图，也不做逐样本在线 SGD / Adam；而是每晚用全部历史从零出发，直接对交叉熵损失求**解析一阶梯度与二阶对角海森（曲率）**，用纯 Python 标准库执行**循环坐标牛顿下降（CCD）**。对单行样本 $i$（$x_{i,j} \in \{0, 1\}$），按链式法则有：

$$
\frac{\partial \ell_i}{\partial z_i} = p_i - y_i, \qquad \frac{\partial^2 \ell_i}{\partial z_i^2} = p_i(1 - p_i), \qquad \frac{\partial z_i}{\partial b} = 1, \quad \frac{\partial z_i}{\partial w_j} = x_{i,j}
$$

将其按样本权重 $q_i$ 对特征 $j$ 出现的行集合 $I_j = \{i : x_{i,j} = 1\}$（偏置 $b$ 取全部行）求和，再叠加上 L2 惩罚项 $\frac{\lambda_j}{2}\theta_j^2$ 的导数 $\lambda_j \theta_j$ 与二阶导 $\lambda_j$，即可构造每个坐标带曲率保护与步长截断的坐标牛顿更新：

1. **确定性初始化**：全部特征按信号元组规范字典序编号，初始化 $b = 0, w = 0, z_i = 0$，保证结果完全确定、与事件输入顺序无关。
2. **逐坐标梯度、曲率与步长更新**：每轮扫描先更新偏置 $b$，再按字典序遍历每个特征坐标 $j$（仅访问特征 $j$ 出现的样本行 $I_j$）：

   $$
   p_i = \sigma(z_i), \qquad g_j = \frac{\partial J}{\partial \theta_j} = \lambda_j \theta_j + \sum_{i \in I_j} q_i (p_i - y_i)
   $$

   $$
   H_j = \lambda_j + 10^{-6} + \sum_{i \in I_j} q_i \max\big(p_i(1 - p_i),\; 10^{-4}\big)
   $$

   $$
   \Delta_j = \operatorname{clip}\!\left(-\frac{g_j}{H_j},\; -2.0,\; 2.0\right)
   $$

   其中曲率下界 $10^{-4}$ 与海森护栏 $10^{-6}$ 用于防止 sigmoid 饱和区二阶导趋近零引发步长爆炸，步长夹紧在 $[-2.0, 2.0]$ 用于限制极端单步跳变（这是带阻尼与截断的近似坐标牛顿步，而非无约束精确线搜索）。当 $|\Delta_j| > 10^{-7}$ 时，**原地同步更新**参数与受影响样本的缓存线性分数：

   $$
   \theta_j \leftarrow \theta_j + \Delta_j, \qquad z_i \leftarrow z_i + \Delta_j \quad (\forall i \in I_j)
   $$

   这样下一个坐标 $j+1$ 立刻基于更新后的 $p_i = \sigma(z_i)$ 计算梯度（Gauss-Seidel 风格），在常规稀疏行为特征下通常较快收敛。
3. **双停机条件**：当单轮最大坐标步长 $\max_j |\Delta_j| < 10^{-4}$ 且最大绝对 KKT 梯度残差 $\|\nabla J(b, w)\|_\infty < 10^{-4}$ 时提前收敛结束；否则最多执行 `ccd_sweeps = 30` 轮扫描（高共线性或极端极小正则下可能触及轮数上限后截断返回）。

### 3.3 六桶经验贝叶斯尾生存曲线

逻辑回归刻画的是“今天这种上下文下，这件事会不会做”，但白天不同时刻剩下的机会随时间流逝而单调减少——例如“早上写站会纪要”到晚上 9 点还没做，今天再做的可能性应大幅下降。Habitus 用**全段经验贝叶斯尾生存曲线**刻画这一日内时间衰减（`habitus/scene/weights/progress.py`、`training.py`）：

1. **等宽本地时间分桶**：默认 $B = 6$ 个等宽 4 小时桶（`00–04`、`04–08`、`08–12`、`12–16`、`16–20`、`20–24`）。使用时刻自带的本地时区偏移计算相对当日零点的微秒数，按整数算术映射：

   $$
   k(t) = \operatorname{clip}\!\left(\left\lfloor \frac{\text{elapsed}_{\mu s}(t) \cdot B}{86\,400\,000\,000} \right\rfloor,\; 0,\; B - 1\right)
   $$

2. **自然完成的独立计数与独立衰减时钟**：每个词分两组统计——第 1 段（$g = 1$）与第 2+ 段（$g = 2+$）。每组只纳入**非被提醒**（`not segment.reminded`）的 `DONE / NOT_DONE` 段来建立该组独立的活跃日衰减时钟，再把其中自然完成段集合 $\mathcal{S}_{w,g}^{\text{nat}} = \{s \in (w, g) : y_s = \text{DONE},\; \neg\text{reminded}_s\}$ 的结束时刻 $e_s$（即行为开始时刻）按活跃日权重累加到对应桶：

   $$
   c_{w,g,k} = \sum_{s \in \mathcal{S}_{w,g}^{\text{nat}}} a_s^{\text{nat}} \cdot \mathbf{1}[k(e_s) = k]
   $$

   因为衰减时钟排除了**被提醒段本身**（`not segment.reminded`），被提醒发生的第 1 段不会推进第 1 段的活跃日衰减时钟，因此连续多天被提醒完成第 1 段不会把该词第 1 段的自然时段分布衰减冲刷掉，且整套曲线与 `learn_reminded` 开关严格无关。（注意：若第 1 段被提醒完成后当天后续还产生了非被提醒的未完成末段，该末段属于第 2+ 段，仍会正常推进重复段 $g = 2+$ 的活跃日衰减时钟。）
3. **用户共享先验 $\pi_{\text{user}}$**：取当前 lane 内全部拥有自然第 1 段完成计数的词集合 $V$，先将每个词的第 1 段计数归一化为分布 $p_{w,k}$，再**按词等权平均**（防止超高频词垄断先验），加 Dirichlet 平滑 $\varepsilon = 0.05$：

   $$
   \bar{p}_k = \frac{1}{|V|} \sum_{w \in V} \frac{c_{w,1,k}}{\sum_{j=0}^{B-1} c_{w,1,j}}, \qquad \pi_{\text{user},k} = \frac{\bar{p}_k + \varepsilon}{1 + B \varepsilon}
   $$

   若 $V$ 为空，则 $\pi_{\text{user}}$ 退化为均匀分布 $1/B$。
4. **逐词后验收缩与尾生存**：以先验强度 $\alpha = 5.0$ 将每词每组的计数向 $\pi_{\text{user}}$ 收缩（冷启动词自动平滑退回用户先验），自右向左累加得到单调非增尾生存曲线并设下界 $10^{-8}$：

   $$
   \widehat{p}_{w,g,k} = \frac{c_{w,g,k} + \alpha\,\pi_{\text{user},k}}{\sum_{j=0}^{B-1} c_{w,g,j} + \alpha}, \qquad R_{w,g}(k) = \operatorname{clip}\!\left(\sum_{j=k}^{B-1} \widehat{p}_{w,g,j},\; 10^{-8},\; 1.0\right)
   $$

   结果分别存为 `survival`（第 1 段）与 `survival_repeat`（第 2+ 段），且恒有 $R_{w,g}(0) = 1.0$。

### 3.4 完整推理公式与实时拨钟

推理时，给定词 $w$、当前段号 $s$、当前累计信号集合 $X_s(t)$ 与评估时刻 $t$，发生把握为（`habitus/scene/weights/model.py`）：

$$
P_{w,s}(t) = \sigma\!\left(b_w + \sum_{f \in X_s(t)} w_{w,f} + \beta \ln R_{w, g(s)}\big(k(t)\big)\right), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}, \quad \beta = 0.6
$$

等价地，尾生存项在**赔率（odds）空间**做幂次折减（不是直接把基础概率乘以 $R^\beta$）：

$$
\frac{P_{w,s}(t)}{1 - P_{w,s}(t)} = \exp\!\left(b_w + \sum_{f \in X_s(t)} w_{w,f}\right) \cdot \Big[R_{w, g(s)}\big(k(t)\big)\Big]^{\beta}
$$

由于 $0 < R \le 1$，随着一天时间推进到该词通常不再发生的晚间时段，$\ln R \le 0$ 平滑拉低 logit，自然抑制过晚的误报。

**推理拨钟与夏令时防护**：
- **训练期**（`advance_progress = False`）不插入纯时钟时刻；
- **日间/夜间切段期**（`advance_progress = True`）当有事件结束但无新特征且桶号严格前进时，补记 `new = ()` 的纯时钟时刻；
- **白天实时评估**（`DaytimeGate._judge`）仅在同时满足 `survival_beta > 0`、`local_seen.date() == seen.day`、`local_seen_utc > last.at_utc` 且 `bucket(local_seen) > bucket(last.at)` 时，才把实时评估时刻推进至 `local_seen`（用于计算实时概率，而 `formed_at` 仍保留 `last.at`），避免夏令时回拨导致桶号倒退而“复活”已过期的高分机会。

---

## 4. 提醒门禁与夜间结算（`habitus.scene.gate/v2`）

概率高不等于立刻提醒。门禁层将预测分数转化为受控的打扰决策，白天只读**早于当天的最晚一份提醒表**，每晚结算时生成当晚新表供次日使用。

### 4.1 校准基准门槛与 `0.70–0.95` 动态调节机制

门禁目标档位 `scene.gate.target` 只允许三个离散值，经固定校准公式映射为基准门槛 $L = \operatorname{round}(0.90 - \text{target}, 10)$：

| `scene.gate.target` | 基准门槛 `line`（$L$） | 默认可调生效区间（至 `ceiling = 0.95`） | 适用偏好 |
|---:|---:|---:|---|
| `0.15` | `0.75` | `0.75 – 0.95` | 更保守、更少打扰 |
| `0.20`（默认） | `0.70` | `0.70 – 0.95` | 均衡默认 |
| `0.25` | `0.65` | `0.65 – 0.95` | 更积极提醒 |

> 说明：`target` 是用于映射初始校准线的离散档位参数，源码不会按滚动经验误报率自动重拟合全局基准线，不构成实测误报率严格等于 `target` 的数学承诺。

每个行为词维护独立的 `WordGate(offset, muted_until)` 状态（默认 `offset = 0.0`、`muted_until = None`），当日生效门槛为：

$$
T_w = \min\!\big(\text{ceiling},\; \operatorname{round}(L + \text{offset}_w,\; 10)\big)
$$

**门禁门槛调节不是梯度下降，而是夜间结算的离散规则状态机**（白天只读前晚表，所有变动在次日生效）。默认参数 `ceiling = 0.95`、`offset_step = 0.08`、`offset_cap = 0.30` 下，以默认基准线 $L = 0.70$ 为例，生效门槛 $T_w$ 在 **`0.70` 到 `0.95`** 之间逐级升降：

| 调节方向 | 触发条件摘要（详规见 4.3 节） | `offset` 变化公式 | 默认 `L = 0.70` 下的阶梯轨迹 |
|---|---|---|---|
| **抬升（更克制）** | 有效显式「负」（`这次不用`，同时开启 7 天独立冷却）；或正宽段已说但 `NOT_DONE`（且 `natural_count >= 5`、未标「已做」） | $\min(0.30,\; \text{offset} + 0.08)$ | `offset`: `0.00 → 0.08 → 0.16 → 0.24 → 0.30`<br/>$T_w$: **`0.70 → 0.78 → 0.86 → 0.94 → 0.95`**（`0.70 + 0.30 = 1.00` 受 `ceiling = 0.95` 封顶） |
| **回落（逐步恢复）** | 已说 `DONE` 判 `说对`；或**未说自然 `DONE`**（仅针对昨晚遗留 `offset > 0` 且当天零惩罚），均要求未在冷却期、`natural_count >= 5` 且事前达到基准线 $L = 0.70$（按符合条件的**每个段**各回落一步） | $\max(0.00,\; \text{offset} - 0.08)$ | 从未触顶（`0.24`）回落：$T_w$ 沿 `0.94 → 0.86 → 0.78 → 0.70`<br/>从封顶（`0.30`）回落：`offset` 沿 `0.30 → 0.22 → 0.14 → 0.06 → 0.00`，$T_w$ 沿 **`0.95 → 0.92 → 0.84 → 0.76 → 0.70`** |
| **保持不变** | `said_after_start` 撞车、`已经做过了`、无有效显式拒绝时的 `UNKNOWN`，或未满 `min_occurrences` 时的非显式拒绝 `NOT_DONE` / 未满足恢复条件的 `DONE` | 不变 | 维持当前 `offset` 与 $T_w$ |

> 说明：中性反馈「知道了」（极性 `中`）是非终结回应，结算直接忽略它，**不会锁定 `offset` 不变**——该段仍按实际行为结果结算（做完判 `说对` 可回落，未做判 `说错` 会抬升）。

设计上的关键闭环：即使某个词因连续误报被推到 `0.95` 几乎不再弹出提醒，只要用户继续稳定自然完成该行为且模型在动作发生前已跨过**基准线 $L = 0.70$**（而非被抬高的 $T_w$），「未说自然完成回落」就会按每个符合条件的段把门槛平滑降回 `0.70`，避免词条永久“死锁”在高门槛。

### 4.2 白天判定顺序与防打扰保护

会话 lane 每正常记下一轮对话后，经 `DaytimeGate.recorded()` 串行执行一次全词评估（`habitus/runtime/daytime_gate.py`）：

1. **短期续话活跃登记**：若本轮选词为「续话」且指向合法本支词，先原子落盘到 `_active_spans.json`（上限 256 词，容忍 $\le 60$ 秒正向时钟抖动并夹回 `seen_utc`），仅用于防打扰，不进入切段与训练。
2. **加载快照**：取盘上最晚权重表（要求 `table.through < day`）和早于 `day` 的最晚提醒表（无则使用 `starting_table`）。
3. **合并当天与前一天事件**：先读未落树判断再读行为树（按 `chain_digest` 去重），保留完成时刻不晚于 `seen_utc + 60s` 的事件做开放段切分，计算各词最新时刻的实时把握。
4. **预筛与 `doing_now` 防打扰**：
   - 若最新时刻把握未达到该词生效门槛 $T_w$，直接跳过；
   - 若 `doing_now` 成立——即存在该词或其下级词的事件或续话活跃区间，按 UTC 满足 $\text{started\_at} \le \text{now}$ 且 $\text{now} - \text{last\_seen} \le 900\text{ 秒}$（`foresight.doing_now_minutes = 15`）——判定用户正在做或刚做完，直接跳过。
5. **四关门禁（`judge_open_segment`）**：按固定顺序 **1 → 2 → 4 → 3** 检查并报告首个未通过的关卡：

| 顺序 | 关卡名称 | 检查条件（默认值） | 未通过判定 |
|---|---|---|---|
| 第 1 关 | 历史自然次数 | `natural_count >= min_occurrences`（5） | `第1关`（`TOO_FEW`） |
| 第 2 关 | 生效门槛 | `confidence >= T_w` | `第2关`（`BELOW_LINE`） |
| 第 4 关 | 每日上限 | 当日该词 `said` 条数未达 `daily_limit`（1） | `第4关`（`DAILY_LIMIT`） |
| 第 3 关 | 拒绝冷却期 | 不满足 `day <= muted_until` | `第3关`（`SILENT`） |
| 全通过 | 允许发布 | — | `说`（`SAY`） |

6. **落日志与发布出口**：同一 `(word, segment_number)` 当天首次通过预筛时写入 `habitus.daytime_gate/v2` 日志（同段不重复写）。判定为 `SAY` 且本段尚未出现在当日 `said` 流水中的活词机会，整份提交 `ReminderOutlet.publish_opportunities()`（前一天晚到的轮次不覆盖今天的出口清单）。

### 4.3 夜间结算、软偏移与独立冷却

夜间换代的 `gate` 步骤用截止日严格早于结算日 $d$ 的最晚权重表重新切出整天各段，把当日 `said` 流水与显式反馈落到对应段后，执行三阶段结算（`habitus/scene/weights/gate.py`）：

**阶段一：全天惩罚预扫（`prescan_penalties`）**
在逐段记账前，先扫描当日所有有效惩罚（包括常规段、零宽段或未挂段的有效显式「负」反馈，以及满足 `natural_count >= min_occurrences` 且未撞车的已说 `NOT_DONE` 段），登记至 `penalized_today`。这保证**同一天未说出的自然完成段绝不会抵消当天已发生的误报或显式拒绝惩罚**。

**阶段二：逐段归类与状态更新**
按 `(word, segment_number)` 顺序结算，归入 7 种 `Bucket`：`开段就结束`（`never_open`）、`说了`（`said`）、`第1关`（`too_few`）、`第2关`（`below_line`）、`第4关`（`daily_limit`）、`静默`（`silent`）、`提醒没说`（`not_taken`）。

对**已说出（`SAID`）**的正宽段，按如下优先级判定：

| 优先级条件 | 计分结果 | 软偏移 `offset` 更新 | 冷却 `muted_until` 更新 |
|---|---|---|---|
| `answer == DONE` 且取走撞车（`said_after_start`） | `不算` | 不变 | 不变 |
| 存在有效显式「负」反馈 | `说错` | $\min(\text{cap}, \text{offset} + 0.08)$ | $\max(\text{existing}, d + 7)$（`reject_cooldown_days > 0`） |
| 存在有效显式「已做」反馈 | `不算` | 不变 | 不变 |
| `answer == UNKNOWN` | `不算` | 不变 | 不变 |
| `answer == DONE` | `说对` | 满足恢复条件时 $\max(0, \text{offset} - 0.08)$ | 不变 |
| `answer == NOT_DONE` | `说错` | 满足 `natural_count >= min_occurrences` 时抬高一步 | 不变 |

- **说对恢复条件**：同时满足 `natural_count >= min_occurrences`、结算日未处于冷却期、且该段在目标开始前已达到**校准基准线** $L$（存在时刻满足 $p \ge L$ 且 $t_{\text{base\_hit}} < \text{ended\_at}$）。注意：显式「正」不会跳过行为事实强制算 `说对`。
- **未说自然完成回落机制**：当某词曾被抬高 `offset > 0` 时，若该词当天不在 `penalized_today` 中、昨晚有可恢复偏移、达到 `min_occurrences`、不在冷却期、当前未说段为自然 `DONE` 且事前命中基准线 $L$，也会将 `offset` 回调一步（`-0.08`）。这样即使高门槛暂时压制了提醒，只要用户继续稳定表现出规律，门槛也会自动平滑回落。
- **显式「负」独立冷却**：冷却期采用闭区间 `day <= muted_until`（例如 3 月 2 日拒绝且默认 7 天，则 3 月 3 日至 3 月 9 日静默，3 月 10 日起解冻），**自然完成不会缩短冷却期**。
- **多提醒顺序边界**：当 `daily_limit = 1`（默认）时每词每天最多一条有效提醒；若配置允许同词同日多次提醒，已说出的 `说对` 仍可能回落同日偏移，受限于 $[0, \text{offset\_cap}]$ 上下界，不同段序可能产生不同最终偏移（冷却截止日不受顺序影响）。

**阶段三：未挂段拒绝落地与状态清理**
将零宽段与未挂段（如提醒到达但未落入正宽段）携带的有效显式「负」反馈统一落地，按当前 `offset_cap` 夹紧并清除截至结算日已到期的 `muted_until`（`muted_until <= settle_day`）。

### 4.4 两天补证回放与白夜对账

- **2 天补证回放、前序指纹与持久化回放检查点**（`FEEDBACK_REPLAY_DAYS = 2`，`habitus/runtime/generation_gate.py`）：因为提醒在过期后还有 24 小时转写补证窗，跨午夜迟到的转写可能在昨日已结算完之后才带来新的 `said` 或终结反馈。每晚换代会探测 `[yesterday - 2, first)`（其中 `first` 为首个待结算日，常态即 `yesterday`）窗口内已结算的日期，按词、到线时刻、提问时刻与终结显式反馈计算规范 SHA-256 指纹 `said_digest`（不含非终结「中」与门禁参数）；每份新写出的 `GateDay` 同时记录前序表指纹 `previous_digest`（兼容读取不含该字段的旧 `v2` 文件），回放与探测遇瞬时读盘失败期间会在提醒表目录内原子维护持久化检查点 `.replay.json`（`habitus.scene.gate_replay/v1`，记录断点日与前序基线表快照，直到受影响日期链结算完成才清除），并由权重表存储与裁剪逻辑在最多 30 天上限内联动保护所需历史权重与提醒表快照。当中间日因读盘失败或缺少权重快照被跳过、后继日基于保守合并结果跨接结算时，该后继 `GateDay` 会成对记录实际输入表 `carried_input` 与被跨接盘上前序表指纹 `bypassed_digest`；即便中间日权重表已永久缺失（清除检查点以避免无限保留）或 `.replay.json` 自身被外部损坏，系统仍记入失败计数并凭 `carried_input` / `bypassed_digest` 避免用旧盘上前序表覆写已合并日，保住已有冷却不被误抹。
- **白夜对账**（`habitus/scene/weights/daytime.py`）：夜间换代会把当天白天日志的每条记录按 `seen_at` 落回夜间重新切出的段，统计 `landed_reached`、`landed_not_reached`、`no_segment`、`extra_same_segment`、`later`（之后做完/已开始/未做/未知）、`missed`（夜间到线但白天未记）以及 `other_table`/`other_gate`，用于观测白夜一致性而不替代夜间真实结算。

---

## 5. 提醒出口、转写实证与防自激归因

### 5.1 固定四选一与极性映射

所有六个宿主共享统一的四选一交互协议（`habitus/pre/conversation/question_evidence.py`）：

| 展示给用户的选项 | 内部极性 | 是否关闭该条提醒的反馈入口 | 对门禁与训练的作用 |
|---|---|---|---|
| `现在就做` | `正` | 是 | 不直接算说对，仍以实际行为发生为准 |
| `这次不用` | `负` | 是 | 判 `说错`、抬高软偏移 `+0.08`、触发 7 天独立冷却；且不标被提醒（归还自然率） |
| `知道了` | `中` | 否 | 非终结回应，结算忽略，不影响冷却与偏移；已展示请求不会再次发放 |
| `已经做过了` | `已做` | 是 | 门禁计为 `不算`（不惩罚），训练侧将该段答案屏蔽为 `UNKNOWN`，不标被提醒 |

### 5.2 机会锚定、三档领取与租约

- **段级机会锚定**：白天发布的 `OpenOpportunity` 以 `(lane, day, kind_token)` 为主题，截止时间 `deadline` 为次日当地零点。出口按 `formed_at >= segment_started_at` 识别同段机会，为唯一未领或唯一在租的机会沿用稳定请求号 `<lane>.<YYYYMMDD>.<kind_token>.r<序号>` 与首次冻结把握。
- **三档领取优先级**（`POST /api/v1/reminders/claim`）：
  1. **第一档**：全新、尚未被领取的请求；
  2. **第二档**：曾被领取、30 分钟租约已过期且尚未经转写实证问出的请求；
  3. **第三档**：名额未满时，回填当前会话自己持有的活跃租约。
  同档按 `(deadline 升序, 首次冻结把握降序, formed_at 升序, 稳定散列)` 排序。租约时长按本地服务时钟计算：$\text{lease\_until} = \min(\text{now}_{\text{server}} + 30\text{ min},\; \text{deadline})$，每次最多领取 `foresight.outlet_claim_limit = 3` 条。
- **防重复与追赶顺延**：同一会话若存在尚未处理完的行为分析积压，Runtime 暂缓发放提醒；当日名额统计同时计入已写 `said` 流水、已确认 `asked` 但尚未投影完成的请求以及所有有效未问出租约。

### 5.3 转写实证与两步提交

`claim()` 只写领取状态与 `claimed` 审计事件，**绝不在领取时写 `said`**。直到宿主后续送回会话转写（`habitus/runtime/foresight_observe.py`）：

1. **绑定提问调用**：匹配现任或历任持有者的宿主与会话，检查提问工具调用落在合法时间窗内（$[\text{first\_claimed} - 2\text{ s},\; \max(\text{deadline}, \text{latest\_claimed}) + 30\text{ min}]$），包含至少 2 个不同固定选项，并通过 `request_id` 或规范化题文唯一归属（有歧义不猜）。
2. **确认真实展示**：仅当工具结果成功展示（排除 `ERROR` / `CANCELLED` 及异步拒绝）或收到匹配的异步回应时，记录 `asked`，并按两步提交先写 `feedback` 审计流水（按 `event_id` 幂等），再向 `said` 流水投影一行（按 `request_id` 去重）。
3. **时间戳语义注意**：`SaidLine.reached_at` 存的是机会首次形成的 `formed_at`；当前新投影的 `SaidLine.claimed_at`（保留历史字段名）实际存的是转写实证的提问时刻 **`asked_at`**。
4. **24 小时补证与清扫**：达到或超过 `deadline + 24h`（`RETENTION`，即 `now >= deadline + 24h`）后，清扫流程为从未问出的请求补记 `expired` 事件；只有投影完成且无暂存反馈时才清理领取状态文件。

### 5.4 显式反馈裁决（`resolve_feedback`）

同一条提醒可能同时存在宿主固定选项作答（`source = "option"`）与模型从后续自由对话判出的回应（`source = "model"`）。裁决规则如下（`habitus/scene/weights/gate_model.py`）：

1. 忽略非终结极性「中」，仅保留 `正 / 负 / 已做`；
2. 若行为答案为 `DONE` 且存在段结束时刻 `ended_at`，忽略 `at >= ended_at` 的晚到回应（`NOT_DONE` / `UNKNOWN` 不套用该截止）；
3. 有效固定选项 `option` 严格优先于模型判定 `model`；
4. 同来源优先级内，按 UTC 选取最早的一条。

### 5.5 被提醒归因与学习通道隔离

每晚换代调用 `mark_reminded()` 对历史事件重标 `reminded`（`habitus/scene/weights/reminded.py`）：

1. 按 `reached_at` 落段：$s^* = \max\{s : u_s \le \text{reached\_at}\}$；每个正宽段最多挂入 1 条 `said`（零宽段、重复落段或找不到段记为未挂段）。
2. 若该段由词 $w$ 自身直接完成（`closer.word == w`）、提问时刻严格早于行为开始（`claimed_at < closer.started_at`，若 `>=` 则判为取走撞车 `said_after_start`），且不存在有效「负」或「已做」反馈，则把本次合并行为的**第一条原始事件**标为 `reminded = True`。

不同完成情形对各学习通道的精确影响如下表：

| 情形 | 增加 `natural_count` / `first_natural` | 参与自然尾生存计数与衰减时钟 | 参与逻辑回归与 `presence` 统计 |
|---|---|---|---|
| 自然直接完成 | 是 | 是 | 是 |
| 被提醒完成（`learn_reminded = true`，默认） | **否** | **否** | 是 |
| 被提醒完成（`learn_reminded = false`） | **否** | **否** | **否**（段答案记 `UNKNOWN`） |
| 有效「负」反馈后直接发生 | 是（归还自然率） | 是 | 是 |
| 有效「已做」反馈后直接发生 | 是 | 对应段屏蔽 | 对应段屏蔽（`excluded_segments`） |
| 下级词发生（对上级词而言） | **否** | **否** | **否**（段答案记 `UNKNOWN`） |

> 精确范围说明：开启 `learn_reminded = true` 时，系统严格隔离的是**自然次数、首自然日与自然尾生存曲线及其衰减时钟**；被提醒完成仍可参与逻辑回归、历史发生日期 `done_days`、`usual_per_day` 与关系卡片 `presence` 统计。如果将 `scene.weights.learn_reminded` 设为 `false`，被提醒段会从逻辑回归与 `presence` 统计中排除（段答案记 `UNKNOWN`），而 `_record_day` 中的 `done_days` 与 `usual_per_day` 仍会记录该次发生。

---

## 6. 端到端数值示例：周四下午写周报

假设词 `写周报` 截至周三的权重表学得如下参数：
- 常数项 $b = -1.20$；
- 特征权重：$w_{(\text{周几}, \text{周四})} = +1.85$、$w_{(\text{自己离上次}, \text{2–8 天})} = +1.10$、$w_{(\text{日型}, \text{工作日})} = +0.35$、$w_{(\text{今天做过}, \text{开例会})} = +0.20$；
- 第 1 段自然 6 桶尾生存曲线（大多在周四下午完成）：$R_{1} = [1.00,\; 0.98,\; 0.96,\; 0.85,\; 0.35,\; 0.04]$，历史自然次数 `natural_count = 8`；
- 周三晚的提醒表处于默认状态：$L = 0.70$，`offset = 0.00`，`muted_until = None`，故生效门槛 $T_w = 0.70$。

**周四 14:30（桶 3：12:00–16:00）**，你刚结束一轮「开例会」相关对话：
1. 线性 logit：$z_{\text{lin}} = -1.20 + 1.85 + 1.10 + 0.35 + 0.20 = +2.30$；
2. 尾生存修正（$R_1(3) = 0.85,\;\beta = 0.6$）：$0.6 \ln(0.85) \approx -0.0975$；
3. 综合把握：$P = \sigma(2.30 - 0.0975) = \sigma(2.2025) \approx 0.900$；
4. 门禁检查：你未在做写周报（`doing_now = False`），第 1 关 `8 >= 5`、第 2 关 `0.900 >= 0.70`、第 4 关今日 0 次 `< 1`、第 3 关无冷却 → 判 `SAY`，发布到提醒出口。

**如果一直拖到 21:00（桶 5：20:00–24:00）还没出现、当天尚未问过，且 21:00 有新一轮会话触发白天重新评估**：
- 尾生存修正降为 $0.6 \ln(0.04) \approx -1.931$；
- 综合把握骤降至 $P = \sigma(2.30 - 1.931) = \sigma(0.369) \approx 0.591 < 0.70$，自动低于门槛、保持安静（若 14:30 曾发布过待领机会，本次重评会将其撤出出口清单；注：若 14:30 发布后全程再无新会话触发重评，出口领取本身不会主动重算概率）。

**周五夜间结算的两种走向**：
- 若周四 14:35 宿主问出后你选了「现在就做」并在 15:10 写出周报：判 `说对`（且该次标为 `reminded = True`，不增加自然次数也不污染尾生存）；
- 若你选了「这次不用」：判 `说错`，`offset` 由 `0.00` 抬升至 `0.08`（新门槛 `0.78`），并设 `muted_until = 周四 + 7 天`，未来 7 天静默冷却；之后若你自然写周报且事前把握达到基准线 `0.70`，`offset` 会在冷却结束后的结算中平滑回调回 `0.00`。

---

## 7. 关键配置参考与验证索引

### 7.1 核心参数默认值

| 配置路径 | 默认值 | 作用 | 源码定义 |
|---|---|---|---|
| `behavior.unwatched_tolerance_seconds` | `1800.0` | 会话未观测空白容差（秒，严格超过才记） | `habitus/config/behavior.py` |
| `temporal.merge_window_minutes` | `45` | 同词相邻开始链式合并窗口（分钟，派生 2700 秒） | `habitus/config/temporal.py` |
| `scene.weights.l2` / `bias_l2` | `4.0` / `0.25` | 特征权重与偏置的 L2 正则系数 | `habitus/config/scene.py` |
| `scene.weights.decay_gamma` | `0.93` | 活跃日指数衰减系数 $\gamma$ | `habitus/config/scene.py` |
| `scene.weights.ccd_sweeps` | `30` | CCD 最大扫描轮数 | `habitus/config/scene.py` |
| `scene.weights.gap_bands` | `[1, 8, 17, 33]` | 距上次发生日分档上界 | `habitus/config/scene.py` |
| `scene.weights.survival_buckets` | `6` | 日内等宽尾生存桶数 $B$ | `habitus/config/scene.py` |
| `scene.weights.survival_beta` | `0.6` | 对数尾生存缩放系数 $\beta$ | `habitus/config/scene.py` |
| `scene.weights.survival_prior_strength` | `5.0` | 经验贝叶斯先验收缩强度 $\alpha$ | `habitus/config/scene.py` |
| `scene.weights.survival_dirichlet_eps` | `0.05` | 用户共享先验 Dirichlet 平滑 $\varepsilon$ | `habitus/config/scene.py` |
| `scene.weights.learn_reminded` | `true` | 逻辑回归与 `presence` 是否学习被提醒完成段 | `habitus/config/scene.py` |
| `scene.gate.min_occurrences` | `5` | 第 1 关历史自然次数下限 | `habitus/config/scene.py` |
| `scene.gate.target` | `0.20` | 目标误报率档位（`0.15` / `0.20` / `0.25`） | `habitus/config/scene.py` |
| `scene.gate.ceiling` | `0.95` | 逐词生效门槛上限 | `habitus/config/scene.py` |
| `scene.gate.offset_step` / `offset_cap` | `0.08` / `0.30` | 软偏移调整步长与上限 | `habitus/config/scene.py` |
| `scene.gate.reject_cooldown_days` | `7` | 显式「负」独立冷却天数 | `habitus/config/scene.py` |
| `scene.gate.daily_limit` | `1` | 每词每日提醒上限（`null` 表示不限） | `habitus/config/scene.py` |
| `foresight.doing_now_minutes` | `15.0` | 白天 `doing_now` 与续话防打扰窗口（分钟） | `habitus/config/foresight.py` |
| `foresight.outlet_lease_minutes` | `30.0` | 提醒领取租约时长（分钟） | `habitus/config/foresight.py` |
| `foresight.outlet_claim_limit` | `3` | 单次最多领取条数（1–20） | `habitus/config/foresight.py` |

### 7.2 源码与测试对照索引

仓库内对每段数学求解、切段边界、门禁状态机与运行时闭环均配有确定性回归测试：

| 验证维度 | 对应测试文件 |
|---|---|
| CCD 的 KKT 残差与独立牛顿求解器对照 | `tests/unit/scene/test_weights_update.py`、`test_weights_reference.py` |
| 6 桶尾生存手算核验与第 1 段被提醒不冲刷 | `tests/unit/scene/test_weights_day_progress.py` |
| 严格因果切段、首自然日截断、上下级与空白覆盖 | `tests/unit/scene/test_weights_rules.py` |
| 极简门禁四关、全天惩罚隔离、冷却与参考对照 | `tests/unit/scene/test_weights_gate.py`、`test_weights_gate_reference.py` |
| 预测表 + 门禁 72 晚端到端接缝 | `tests/unit/scene/test_weights_gate_seam.py`（CI `full-seam` 独立守护） |
| 2 天补证回放、白夜对账与时钟抖动/夏令时 | `tests/unit/runtime/test_generation_gate.py`、`test_daytime_gate.py` |
| 三档领取、转写实证闭环与真实运行时集成 | `tests/unit/runtime/test_foresight_outlet.py`、`tests/integration/test_said_day.py` |
