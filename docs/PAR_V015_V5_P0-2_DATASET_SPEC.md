# P0-2 多用户（群聊）场景数据集规格

日期：2026-12-09
上级：`docs/PAR_V015_V5_PLAN_20261206.md` §3
目的：让「多收节点有代价」可测，使峰值带/目的通道从“输出量旋钮”变成需要权衡的旋钮。

## 1. 现有抽取规则盘点（以代码为准）

### 1.1 图模式

- **节点类型 6 种**：`STATUS / REASON / ACTION / THING / PERSON / EMOTION`。
- **关系类型 8 种**：`CAUSAL / SCENARIO / SEQUENCE / PREFERENCE / SOCIAL / ATTRIBUTE /
  TEMPORAL / TAXONOMIC`，带方向与跳转权重矩阵（`dba_pipeline/core/jump_axis.py`）。
- **gold schema**：`nodes: {id, content, type, deprecated, forgotten}`；
  `edges: {from, to, type}`。
- **对话 schema**（当前）：`dialogs: [{id, scene, covers, turns:[{role, time, text}], temporal}]`，
  其中 `role ∈ {user, assistant}`。

### 1.2 抽取 prompt（`dba_pipeline/extraction/dba.py`）

- **已支持多人**：原文要求「单人对话中对话方转成『用户』、助手转成『助手』；
  **多人对话中，各人按其姓名/昵称归属**（如『阿哲最近在赶设计稿』），不得把其他人一律并入『用户』」。
  → 多用户数据集**不需要改抽取 prompt**。
- 一个事实一个节点；content 为补全指代后的完整陈述；忽略寒暄/客套。
- 长期记忆闸门：稳定身份/偏好/关系/持续处境/有长期影响的重大事件；普通琐事跳过。
- 时间规则：content 禁止相对时间词（刚/今天/最近…），需明确日期；时间节点单独抽取。
- 边连接：同场景内尽量全连；新节点尽量接入已有图；`note` 节点禁止连边。

### 1.3 当前数据的单用户假设在哪

- 对话 `role` 只有 user/assistant，没有 `speaker` / `chat_id` → 群聊无法表达“谁说的”。
- gold 的 id 前缀是 `u*/a*/t*`（单主体 + 助手 + 时间），没有“第二个用户”的位。
- 查询的 `gold_expected` 只标目标用户节点，没有“他人节点作为干扰”的显式字段。

## 2. 设计目标（可测性）

1. **B 类存在**：存在“与目标用户和 query 都无连接、只属于他人”的节点。
2. **跨用户污染真实**：输出里混入他人节点时 judge 会掉分（已在 P0-1 用 K=10 离场注入验证：U −0.90、相关性 −2.37）。
3. **深度有代价**：深跳会跨进他人/无关场景，而不是只在目标用户内部加深。
4. **用户相关性不再是常数**：目标用户节点与“他人节点”在同一图里共存。

## 3. 数据集规格

### 3.1 人物与聊天

- **5 个主体 + 1 个助手**：
  - `u` 目标用户（后端开发，生活叙事同现有 gold）
  - `b` 同事/技术组长（工作线）
  - `c` 朋友（学生时代/社交线）
  - `d` 群友（学习/兴趣线）
  - `a` 助手（自身行为/产出）
- **聊天类型**：
  - 私聊 `p_u`：目标用户 ↔ 助手（现有主体）
  - 群聊 `g1`：u/b/d（工作/项目群）
  - 群聊 `g2`：u/c/d（朋友/活动群）
  - 他人私聊仅作为“系统不可见”的干扰来源时，不作为抽取输入（避免越权），
    他人事实只经群聊进入图谱。

### 3.2 ID 方案（保持 `nid[1]` = 场景，兼容现有分析脚本）

`{subject}{scene}{index}`，其中：

- `subject ∈ {u, b, c, d, a}`（目标用户 / 群友 B/C/D / 助手）
- `scene ∈ {h, c, w, d, s, l, m}`（高中、大专、工作、日常、社交、学习、混合）
- 示例：`uw1`（目标用户·工作）、`bw3`（同事·工作）、`cd2`（朋友·日常）、`ad1`（助手·日常）。

> `nid[1]` 仍是场景字母，`_scene()` 等既有分析不用改。

### 3.3 规模

- 节点 **~240**（目标用户 110 + 他人 90 + 助手 40），边 **~350**。
- 场景沿用现有 7 类，新增 `群聊/共享事件`（不新建 scene 字母，事件节点归到对应场景）。
- 查询 **~90**：8 个现有类别各 ~10 + **B 类 10** + **跨用户陷阱 10**。

### 3.4 共享事件（关键）

每个共享事件在多人视角下各有一条节点，并通过 `SOCIAL`/`SCENARIO` 连到人物节点：

| 事件 | u 视角 | b 视角 | c 视角 | 干扰点 |
|---|---|---|---|---|
| 周六团建 | u 带酒、晚到 | b 订场地、车能坐两人 | c 约散场吃烧烤 | 问“团建地点”时 b 的节点才是答案 |
| 年终奖 | u 不够三个月想跳槽 | b 说年前发 | c 说他们公司发得早 | 问“年终奖”会混入 c 的公司 |
| 项目上线 | u 通宵修 P0 | b 负责评审 | — | 问“谁负责评审”只该出 b |

### 3.5 噪声/污染（照抄 P0-1 的 K=10 方案）

- **切题但非目标用户**：他人同话题节点（如 c 的公司年终奖）。
- **同用户但离题**：目标用户的旧工作、旧关系。
- **过期事实**：`deprecated=true`（换工作、搬家后旧地址）。
- **重复改写**：同一事实的多种说法。
- 不在抽取 prompt 层过滤（它本就该进图），靠检索/峰值带决定收不收。

### 3.6 对话 schema 扩展

```yaml
dialogs:
- id: g1_01
  chat_id: g1
  chat_type: group          # group | private
  scene: 工作开发
  covers: [uw1, bw3, dw2]
  turns:
  - speaker: 小王            # 新增：说话人昵称
    role: user              # 兼容旧字段；群聊中他人也用 user
    time: 10:03
    text: 团建场地我订好了，就在公司楼下那家。
```

### 3.7 gold / 查询字段扩展

```yaml
queries:
- id: q101
  category: shared_event
  text: 周六团建是谁订的场地？
  gold_expected: [bw3]
  declared_user: b            # 明确意图的锚点；follow_up 为 null
  intent_mode: explicit       # explicit | follow_up
  topic_id: null
  topic_participants: [b, u]
  allowed_subjects: [b, u]    # 由 gold 图“人物节点邻域”自动推导
- id: q201
  category: follow_up
  text: 那年终奖到底年前能不能发？
  gold_expected: [bw4, cs4, ds2]
  declared_user: null
  intent_mode: follow_up
  topic_id: topic_bonus
  topic_participants: [u, b, c, d]
  allowed_subjects: [u, b, c, d]
- id: q114
  category: b_class
  text: 外部群友在考什么证？
  gold_expected: []
  off_user_expected: [ew2]
  b_class: true
  allowed_subjects: [e]
```

## 4. 生成与校验流程

1. **手写/模板生成 gold**：复用 `eval/build_comprehensive_gold.py` 的校验
   （id 唯一、边两端存在、类型合法、前缀与主体匹配），新增 user 前缀校验。
2. **LLM 渲染对话**：复用 `eval/gen_comprehensive_dialogs.py` 的“按场景分批 + covers 对齐”，
   每批强制混入 ≥2 个 speaker、≥2 个时间词。
3. **校验清单**：
   - 每个 `covers` 节点都被某轮对话覆盖；
   - 每个他人节点至少经一个群聊进入；
   - B 类查询的 `gold_expected` 为空且 `off_user_expected` 非空；
   - 目标用户节点 / 他人节点比例在 45–60% 区间；
   - `deprecated` 节点不超过 10%。
4. **embedding/图构建**：沿用 bge-m3 + FAISS；图规模 ~240，缓存 key 新增 `comprehensive_multi`。

## 5. 评测设计（已按第一轮冒烟更新）

### 5.1 主评测：5 维 judge + 程序化越界

- **judge 5 维**（1–5）：覆盖度 / 群体建模度 / 话题延续性 / 相关性 / 易理解性。
  - 评测对象是“当前话题相关的用户群体”，不是单用户；
  - `intent_mode=follow_up` 时按 `topic_participants` 判，不看单一 `declared_user`。
- **`out_of_scope_ratio`（程序化）**：输出中**用户主体**（u/b/c/d/e）不在 `allowed_subjects` 内的比例；
  `a`（助手）与 `t`（时间锚）不计入，它们是结构性上下文。
- **`ego_scope` 推导**：声明用户本人 + 其节点经 `SOCIAL` 连到的其他主体；
  follow_up 用 `topic_participants`；B 类用 `[e]`。

### 5.1.1 判定口径：等价类 + 策略选择

- **ΔU ≤ 0.15**（双 judge 平均）视为同一等价类，不排序，只报区间；
- 小差距归为**配置选择**，由越界率/成本决定，不作质量主张；
- `out_of_scope` 是程序化指标，作为 tie-break；U 只给等价类；
- 已知系统性限制单独标注，不混入 U 解读：`band(.10) ≡ full_union`、
  `full` vs `declared_only` 的长度/格式混淆、u 类越界率天然为 0、judge 可能偏好短文本。

### 5.2 第一轮冒烟结果（20 条，qwen + deepseek）

| 维度 | full（多用户） | declared_only（单用户基线） |
|---|---:|---:|
| 覆盖度 | **4.84 / 4.40** | 4.26 / 3.70 |
| 群体建模度 | **3.84 / 3.60** | 3.00 / 2.70 |
| 话题延续性 | **4.74 / 4.40** | 4.37 / 4.00 |
| 相关性 | 3.68 / **4.40** | **4.26** / 4.10 |
| 易理解性 | 4.11 / 3.85 | **4.58 / 4.40** |
| 越界率 | **0.173** | 0.000 |

结论：full 用约 17% 的越界代价，换到覆盖度 / 群体建模度 / 话题延续性的稳定提升；
易理解性是稳定代价；相关性两个 judge 方向不一致，不作头号指标。

### 5.3 深度扫描结果（20 条，双 judge）

U 权重：覆盖 0.35 / 群体 0.30 / 话题 0.15 / 相关 0.10 / 易理解 0.10。

| arm | 覆盖 | 群体 | 话题 | 相关 | 易理解 | U（qwen/deepseek） | 越界率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| hop1 | 4.75 / 3.60 | 3.35 / 2.60 | 4.85 / 3.80 | 4.95 / 4.05 | 4.95 / 4.05 | 4.38 / 3.42 | 0.100 |
| hop3 | 4.90 / 4.35 | 4.25 / 3.60 | 4.95 / 4.30 | 4.35 / 4.30 | 4.50 / 3.80 | **4.62 / 4.06** | 0.118 |
| hop5 | 4.95 / 4.30 | 4.40 / 3.55 | 4.95 / 4.15 | 4.05 / 4.10 | 4.65 / 3.70 | 4.67 / 3.97 | 0.181 |

结论：

- 大头在 **1→3**；**3→5 无可靠 U 收益**（qwen +0.05 / deepseek −0.09），越界率 0.118→0.181。
- 与单用户图（hop3→5 仍升）相反：**多用户图把深度最优从 hop5 拉回 hop3**，"深度有代价"成立。

### 5.4 峰值带对照（44 条，4 臂，双 judge）

| arm | U（qwen/deepseek） | 越界率 |
|---|---:|---:|
| peak_only (δ=0) | 3.83 / 2.98 | 0.164 |
| band(.05) | 4.46 / 3.93 | 0.209 |
| band(.10) | 4.53 / 4.18 | 0.254 |
| full_union | 4.52 / 4.19 | 0.254 |

结论（修正 20 条版本）：

- 20 条"band > full_union"未在 44 条复现；band10 ≈ full（同 U、同越界 0.254）。
- δ=0.10 仍是空操作；δ=0.05 是"−18% 越界、−0.07/−0.25 U"的取舍，不是免费提升。
- peak_only 太窄。
- **B 类（q114–116）**：gold 外部节点**均被检索到**（q114/115: `ew2,ew3`；q116: `ew1`）；
  但输出同时含大量 u/b/c/d，`oos` 仍 0.94–0.98。→ B 类是**精度/稀释**问题，不是召回失败；
  `oos` 不适用于 B 类，应改看 gold 外部节点是否在输出及其排名。

### 5.5 剩余问题分诊

| 问题 | 判定 | 处理 |
|---|---|---|
| `band(.10) ≒ full_union` | 次要 | 聚合同义（仅 3/44 故事相同，长度/越界同）；只用 δ=.05 作真 band |
| `full` vs `declared_only` 长度混淆 | **真问题** | 长度-易理解 Spearman −0.3~−0.5；控长度或作协变量 |
| judge 偏好短文本 | **真问题** | 同上，系统性偏置 |
| u 类越界率=0 | 次要/范围外 | 改名 `cross_subject_oos`，只声称跨主体污染 |
| "B 类外部节点不可达" | **误判，已撤回** | `ew*` 实际被检索；B 类看 gold external recall + rank |
| 20→44 翻转 | 已被等价类吸收 | δ=.05/.10 同档，不是矛盾 |

仍待：群聊对话渲染（抽取端到端）。

## 6. 代码改动清单

| 位置 | 改动 | 必要性 |
|---|---|---|
| 抽取 prompt | 无需改（已支持多人） | — |
| 对话 loader | 读 `speaker/chat_id/chat_type`，无则回退旧格式 | 必须 |
| `build_comprehensive_gold.py` | 新增 user 前缀与校验；复制为 `build_multiuser_gold.py` | 必须 |
| `gen_comprehensive_dialogs.py` | 增加 speaker 轮转与群聊模板 | 必须 |
| 查询 YAML | 新增 `off_user_expected/b_class/declared_user/intent_mode/topic_*/allowed_subjects` | 已完成 |
| `build_multiuser_gold.py` | 生成 205 节点 / 350 边 / 100 查询 | 已完成 |
| `build_multiuser_smoke.py` | 20 条 × full/declared_only 双臂上下文 | 已完成 |
| `judge_multiuser.py` | 5 维 judge（覆盖/群体/话题/相关/易理解） | 已完成 |
| `recompute_multiuser_scope.py` | ego-scope + 用户主体越界率 | 已完成 |
| `analyze_multiuser.py` | 双 judge 均值 + 越界率汇总 | 已完成 |
| retriever | 不改；可选 `seed_cos_min` 降低跨用户种子 | 可选 |

## 7. 风险

- **judge 已证对离场内容敏感**（−0.9 U），但若他人节点与目标用户话题高度相似，judge 可能不区分；
  需要用 `b_class` + `off_user_expected` 做人工抽检。
- **跨用户 SOCIAL 边**会让“共享事件”天然连到他人节点；这是要测的，不是 bug，但需在 gold 里区分
  “共享事件该出谁”和“私事不该出他人”。
- **规模膨胀**：240 节点、90 查询仍在可手工核验范围；超过 300 节点需改为程序化校验 + 抽样人工复核。
