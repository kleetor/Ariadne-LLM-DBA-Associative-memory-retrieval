# SPDX-License-Identifier: AGPL-3.0-only

"""
完整检索入口：串联跳转轴 + 目的回归 + 寻峰终止

核心算法：Purpose-Driven Associative Retrieval
"""

import logging
import re
import numpy as np
from typing import Any, Callable, List, Tuple, Dict, Optional

from langchain_openai import ChatOpenAI
from langchain_core.embeddings import Embeddings

from dba_pipeline.core.jump_axis import get_jump_weight, NodeType, RelationType
from dba_pipeline.core.purpose import PurposeModel
from dba_pipeline.core.purpose_frame import PurposeFrame
from dba_pipeline.core.peak_find import PeakFinder, resolve_peak_tolerance
from dba_pipeline.graph.memory_graph import MemoryGraph
from dba_pipeline.llm.inference import InferenceEngine, _STORY_MAX_CHARS
from dba_pipeline.embedding.store import VectorStore

# `max_peak_nodes` 的哨兵值：**-1 = 按叙事篇幅预算自适应条数**（精确证据路由用）。
# 0 仍表示"不限"（历史语义，见 `retrieve()` 的 docstring）。
PEAK_NODES_AUTO = -1

logger = logging.getLogger(__name__)

# 阶段观测回调：on_stage(stage, info)，供面板「调用测试」把链路每一段展示出来。
StageHook = Optional[Callable[[str, Dict[str, Any]], None]]


def emit_stage(on_stage: StageHook, stage: str, **info) -> None:
    """把阶段事件交给调用方。

    观测是旁路：回调抛错只记 debug 日志，绝不打断检索本身。
    """
    if on_stage is None:
        return
    try:
        on_stage(stage, info)
    except Exception:
        logging.getLogger(__name__).debug("阶段回调失败（忽略）", exc_info=True)


def _rel_value(rel_type: Any) -> Any:
    """关系类型可能是枚举，转成可序列化的值"""
    return getattr(rel_type, "value", rel_type)


def _hop_digest(combined: Dict[str, Dict], limit: int = 8) -> List[Dict[str, Any]]:
    """每跳候选摘要（按组合得分降序取前 limit 条），供面板展示扩展轨迹"""
    ordered = sorted(combined.values(), key=lambda x: x["combined_score"], reverse=True)
    return [
        {
            "id": c["id"],
            "from": c["from"],
            "rel_type": _rel_value(c["rel_type"]),
            "is_reverse": c["is_reverse"],
            "combined_score": round(float(c["combined_score"]), 4),
            "purpose_score": round(float(c["purpose_score"]), 4),
            "jump_weight": round(float(c["jump_weight"]), 4),
        }
        for c in ordered[:limit]
    ]

# ── 时期词表（单一来源）──────────────────────────────────────────────────
# 历史上「锚点白名单」(TOOL_TIME_ANCHOR_RE) 与「查询校验词表」是两份独立正则，
# 结果出现一批"锚点能定位、查询却不校验"的词（今天 / 上个月 / 大二上学期 …），
# 这些查询会静默走 fallback。这里把时期词集中定义成四类：
#
#   (1) 绝对时期词 → 查询出现时**字面硬校验**      _explicit_periods
#   (2) 模糊时期词 → 查询出现时按**映射集合软校验** _fuzzy_periods
#   (3) 人生阶段词 → 查询出现时按**同族阶段软校验** _era_periods
#   (4) 仅锚点词   → 只用于识别锚点、**不做查询校验**（日常语境里太常见，
#                    例如「晚上」「工作」，硬校验会把正常查询误判为拒答）
#
# 覆盖情况由 eval/test_timestamp_chain.py 的「时期词覆盖检查」兜底，防止再次漂移。

# (1) 绝对时期词。注意「周X」必须排在裸「上周/这周」之前：否则「上周三」会被拆成
#     「上周」，与库中的「上周五」锚点误判为同一时期（实测跨期漂移的来源之一）。
_EXPLICIT_TOKENS = (
    r"\d{1,2}月\d{1,2}[日号]?", r"\d{1,2}[日号]", r"\d{1,2}月",
    r"[这上本下前那]?周[一二三四五六日天]",
    "昨天", "明天", "前天", "今天",
    "上周", "这周", "本周", "下周",
    "上个月", "这个月", "下个月",
    "去年", "今年", "明年", "前年",
    "寒假", "暑假", "上学期", "下学期", "上半年", "下半年", "年底", "年初",
)
_EXPLICIT_PERIOD_RE = re.compile("|".join(_EXPLICIT_TOKENS))


def _explicit_periods(text: str) -> set:
    """抽取文本中的显式日期/时期词，供时序命中的字面校验使用。"""
    return set(m.group(0) for m in _EXPLICIT_PERIOD_RE.finditer(text or ""))


# (2) 模糊时期词——没有字面日期可校验，但可映射到「合理的锚点字面集合」做软校验。
# 动机：查询「前几天」时，若库中根本没有任何近期锚点，旧逻辑会静默退回语义最近邻
# （实测会捞出「这周二」这类仅语义相近的锚点），调用方拿不到任何"这是回退"的信号。
# 映射策略：只放行语义上确实覆盖该模糊词的时间表述，其余一律拒答。
# 边界按"该词的时间跨度"划线——「前几天」不含一周前的「上周三」，「这两天」不含上周；
# 而「最近」「那天」本身跨度就大，允许覆盖到上周。
_FUZZY_PERIOD_RULES = (
    # 回溯性的"前几天"：仅 3~6 天前的范围，不含"上周"
    (("前几天", "前两天", "前些天", "头几天"),
     ("前天", "大前天", "前几天", "前两天", "前些天")),
    # "这两天 / 这几天"：只覆盖当下前后一两天
    (("这两天", "这几天"),
     ("这两天", "这几天", "昨天", "今天", "前天")),
    # 注：「最近 / 近来 / 这段时间」刻意**不做查询校验**——跨度过大且在日常查询里极常见，
    # 一旦库中无该类锚点就会被判成"无该时段记录"，而实际上库里可能有大量普通节点，
    # 这个提示是错的。它们仍可作锚点（见 _ANCHOR_ONLY_TOKENS），查询走 fallback 并带信号。
    # "那天 / 当天 / 当时"：特指某个已被提及的过去时点，可能落在一周前
    (("那会儿", "那时候", "那天", "当天", "当时"),
     ("那天", "当天", "当时", "那天晚上", "上周", "这周")),
    # "后来 / 之后"：承接一个紧接着的后续时点，库中通常需要显式"后来/第二天"
    (("后来", "之后", "随后"),
     ("后来", "之后", "随后", "第二天", "次日")),
)

_FUZZY_TOKENS = tuple(
    w for words, _ in _FUZZY_PERIOD_RULES for w in words
)


def _fuzzy_periods(text: str):
    """抽取查询中的模糊时期词，返回 [(命中的查询词, 可接受锚点子串元组), ...]"""
    t = text or ""
    out = []
    for words, anchors in _FUZZY_PERIOD_RULES:
        hit = [w for w in words if w in t]
        if hit:
            out.append((hit[0], anchors))
    return out


# (3) 人生阶段词——查询出现时，锚点须是**同族阶段词**（「高中」不匹配「大学」）。
# 按学段分族：只用一张"全部阶段词"的平表会让「大二」匹配到「高一」（实测误配）。
_ERA_FAMILY = {
    "高中": ("高中", "高一", "高二", "高三"),
    "高一": ("高中", "高一", "高二", "高三"),
    "高二": ("高中", "高一", "高二", "高三"),
    "高三": ("高中", "高一", "高二", "高三"),
    "大学": ("大学", "大一", "大二", "大三", "大四"),
    "大一": ("大学", "大一", "大二", "大三", "大四"),
    "大二": ("大学", "大一", "大二", "大三", "大四"),
    "大三": ("大学", "大一", "大二", "大三", "大四"),
    "大四": ("大学", "大一", "大二", "大三", "大四"),
    "大专": ("大专",),
}
_ERA_TOKENS = tuple(_ERA_FAMILY)


def _era_periods(text: str):
    """抽取查询中的人生阶段词，返回命中的词列表"""
    t = text or ""
    return [w for w in _ERA_TOKENS if w in t]


def _era_acceptable(words) -> tuple:
    """查询命中的阶段词 → 同族阶段词集合（用于软校验）"""
    out = []
    for w in words:
        for a in _ERA_FAMILY.get(w, (w,)):
            if a not in out:
                out.append(a)
    return tuple(out)


def _period_literals(text: str) -> set:
    """文本自带的时期字面集合（显式 + 模糊词 + 人生阶段词）"""
    t = text or ""
    lit = set(_explicit_periods(t))
    lit |= {w for w, _ in _fuzzy_periods(t)}
    lit |= set(_era_periods(t))
    return lit


def _time_consistency(anchor_acceptable, fact_content: str, fact_periods: set):
    """判断事实自带的时期词与锚点是否相容。

    Returns True（相容）/ False（显式冲突）/ None（无法判定）。

    三层判断，顺序不能颠倒：
    1. 事实的时期字面与锚点可接受集有交集 → 相容；
    2. 锚点的可接受串**出现在事实文本里** → 相容（如锚点「那天」的可接受集含「上周」，
       而事实写的是「上周三」——集合不交但字面包含，属同义）；
    3. 事实自带时期词、且以上都不成立 → 显式冲突；
    4. 事实没有时期词、锚点也无映射 → 无法判定。
    """
    if not anchor_acceptable:
        return None
    if fact_periods & anchor_acceptable:
        return True
    if any(a in fact_content for a in anchor_acceptable):
        return True
    if fact_periods:
        return False
    return None


def _anchor_acceptable_periods(anchor_text: str):
    """锚点可覆盖的时期字面集合；锚点本身不含时期词时返回 None（无法判定）。

    用于兜底 TEMPORAL 边的错配：事实自带的时期词若与该集合完全不相交，说明它很可能
    不属于这个时段。注意它**只能抓显式冲突**（如把「今天」挂到「上周三」上），
    对"同区间内挂错事件"（如把别的「前天」事件挂到「前几天」上）无能为力——
    那需要 source 层才能发现。
    """
    t = anchor_text or ""
    lit = _period_literals(t)
    # 人生阶段词按学段同族展开（「大学」锚点应接受「大二」等），与查询侧口径一致
    lit |= set(_era_acceptable(_era_periods(t)))
    for _, anchors in _fuzzy_periods(t):
        lit |= set(anchors)
    return lit or None


# (4) 仅作锚点、不做查询校验的词
_ANCHOR_ONLY_TOKENS = (
    r"\d{1,4}年", r"\d{1,2}号", r"\d{1,2}日",
    r"^[这上本下前那]?周",
    "凌晨", "早上", "上午", "中午", "下午", "晚上",
    "那段时间", "近年来", "工作", "毕业", "入职", "开学",
    # 跨度过大、日常语境太常见，只作锚点、不做查询校验（见 _FUZZY_PERIOD_RULES 注释）
    "最近", "近来", "这段时间",
    # 模糊词的"承接型"锚点：可作为锚点被定位，但查询里出现时不单独触发校验
    "第二天", "次日",
)


# 独立时序工具 temporal_lookup 用的时间锚点判定：覆盖绝对时期 + 指示词 + 人生阶段。
# 模糊时期词同样要列入：LLM 会把「前几天/这两天/后来」抽成 THING 锚点节点，
# 白名单缺了它们就会出现"锚点存在、却定位不到"（实测「前几天」节点被漏掉）。
TOOL_TIME_ANCHOR_RE = re.compile("|".join(
    _EXPLICIT_TOKENS + _FUZZY_TOKENS + _ERA_TOKENS + _ANCHOR_ONLY_TOKENS
))


class PurposeDrivenRetriever:
    """目的驱动的联想记忆检索器（完整链路）

    关于 `purpose_filter_threshold`：它是**余弦阈值**，与 embedding 模型强绑定，不是通用常数。
    0.2 是 bge-large-zh-v1.5 时代的标定值（该模型下「缓解 vs 喝咖啡」
    余弦落在 0.2–0.3，取 0.3 会误杀功能等价候选）。换 bge-m3 后实测「必须放过」的那类
    样本最低余弦升到 0.404，故默认值上移到 0.30（保留同构安全余量）。换模型必须重标——
    见 eval/probe_threshold_retune.py。
    """

    def __init__(
        self,
        llm: ChatOpenAI,
        embeddings: Embeddings,
        graph: MemoryGraph,
        vector_store: VectorStore,
        inference: InferenceEngine,
        distance_decay: float = 0.85,
        jump_weight_coef: float = 0.5,
        purpose_weight_coef: float = 0.5,
        purpose_filter_threshold: float = 0.30,
        purpose_filter_decay: float = 0.0,
        purpose_filter_sigma: float = 0.0,
        purpose_filter_percentile: float = 0.0,
        purpose_filter_floor: float = 0.0,
        purpose_filter_min_candidates: int = 10,
        peak_tolerance: float = 0.10,
        peak_tolerance_ratio: float = 0.0,
        peak_strict: bool = False,
        path_tracker=None,
    ):
        self.llm = llm
        self.embeddings = embeddings
        self.graph = graph
        self.vector_store = vector_store
        self.inference = inference

        self.purpose_model = PurposeModel(llm, self._embed)
        # `peak_tolerance` 此前**从未被显式传入**，生效值一直是 PeakFinder 的库默认
        # 0.10。现接出入口（ALM 侧可配），并支持**相对带宽**
        # `peak_tolerance_ratio > 0`（见 core.peak_find.resolve_peak_tolerance）。
        # 默认值与旧行为逐字一致：absolute=0.10、ratio=0（走绝对模式）。
        self.peak_finder = PeakFinder(
            patience=2, min_delta=0.015, peak_tolerance=peak_tolerance,
            paper_strict=peak_strict,
        )
        self.peak_tolerance_ratio = peak_tolerance_ratio
        # 观测（只读，来自最近一次 retrieve）；由 _build_result 透出给上层日志
        self._band_stats: Dict[str, Any] = {}
        self._purpose_stats: List[Dict[str, Any]] = []

        self.distance_decay = distance_decay
        self.jump_weight_coef = jump_weight_coef
        self.purpose_weight_coef = purpose_weight_coef
        self.purpose_filter_threshold = purpose_filter_threshold
        self.purpose_filter_decay = purpose_filter_decay
        # 相对目的阈值（T1）：>0 时每跳用 `μ + k·σ` 替换绝对 τ。
        # 为什么需要：绝对 τ 的语义随 embedding 漂移（bge-m3 的"无关基线"高达 0.40–0.55，
        # bge-large-zh 只有 0.27），同一个 0.30 在两套模型上代表完全不同的强度。
        # 相对形式只依赖**本跳候选自身的分布**，因而与模型尺度无关。
        # 默认 0 = 走绝对阈值，行为与改造前逐字一致。
        self.purpose_filter_sigma = purpose_filter_sigma
        # 分位点模式（T2）：>0 时每跳按本跳候选目的余弦的该分位点过滤。
        # 与绝对值模式不同，它只依赖**本跳候选自身的排序**，跨语料/embedding 尺度稳定。
        # 两个附加约束：
        #   floor：绝对下限，保留"弃权"能力——纯相对阈值会永远保留 q% 候选，
        #          连"该返回空"的查询也会被填满；
        #   min_candidates：候选太小时分位数不稳定，回落绝对阈值。
        self.purpose_filter_percentile = purpose_filter_percentile
        self.purpose_filter_floor = purpose_filter_floor
        self.purpose_filter_min_candidates = purpose_filter_min_candidates
        self.path_tracker = path_tracker  # 可选：PathTracker 实例

    @property
    def peak_tolerance(self) -> float:
        """峰值容忍带绝对带宽（代理到 PeakFinder）。

        运行时调参（`params.apply`）通过 setattr 写回；若只写实例属性，
        PeakFinder 内部的取值不会变，调参看起来"成功"但检索行为不变。
        """
        return self.peak_finder.peak_tolerance

    @peak_tolerance.setter
    def peak_tolerance(self, value: float) -> None:
        self.peak_finder.peak_tolerance = float(value)

    def _get_hop_threshold(self, hop: int) -> float:
        """计算当前跳数的有效过滤阈值

        若 purpose_filter_decay > 0，使用递减公式：
            threshold_hop = purpose_filter_threshold × purpose_filter_decay^hop
        否则使用固定阈值。
        """
        if self.purpose_filter_decay > 0.0:
            return self.purpose_filter_threshold * (self.purpose_filter_decay ** hop)
        return self.purpose_filter_threshold

    def _frame_scores(
        self,
        ids: List[str],
        emb_scores: np.ndarray,
        frame: PurposeFrame,
        weights: Tuple[float, float, float],
        rel_types: Optional[List[Any]] = None,
        anchor_scores: Optional[np.ndarray] = None,
        anchor: float = 0.0,
    ) -> np.ndarray:
        """把「嵌入余弦」与「帧亲和」合成为目的关联度。

        只在调用方显式传入 `purpose_frame` 时启用；默认路径不经过这里，行为与改造前一致。

        **乘性门控**，不是加性奖励：`ps = 话题相似 × (w_emb + w_type·类型亲和 + w_rel·关系亲和)`。
        加性形式（`w_e·余弦 + w_t·亲和`）实测会让类型先验压过话题——倾诉（情绪先验）会把
        「作息」情节的 status/emotion 节点当成证据拽进来，gold recall 从 0.58 掉到 0.23。
        乘性形式保证：话题不像的节点，类型再对也拿不到高分。

        `anchor_scores`（与 query 原文的余弦）是帧的第三维 `{主体}`：目的短语本身不含
        「说的是谁的哪一段」，只带类型偏好时会把别的情节里同类型的节点（学习焦虑的
        「助手建议」）当成推荐结果。`anchor>0` 时话题相似 = `(1-anchor)·目的余弦 + anchor·query 余弦`，
        类型偏好只在当前情节内生效。

        关系项只在扩展轮可用（种子轮没有入边），故种子轮把权重在 (w_emb, w_type) 上
        重新归一——否则一个常数项会把 hop0 的 μ 整体抬高，寻峰的斜率又被尺度带偏。
        """
        emb = np.asarray(emb_scores, dtype=float)
        topic = emb
        if anchor_scores is not None and anchor > 0:
            topic = (1.0 - float(anchor)) * emb + float(anchor) * np.asarray(anchor_scores, dtype=float)
        w_e, w_t, w_r = (float(w) for w in weights)
        aff = np.array([frame.type_affinity(self.graph.get_node_type(i)) for i in ids],
                       dtype=float)
        if rel_types is None:
            total = (w_e + w_t) or 1.0
            gate = (w_e + w_t * aff) / total
            return topic * gate
        total = (w_e + w_t + w_r) or 1.0
        rel = np.array([frame.rel_affinity(rt) for rt in rel_types], dtype=float)
        gate = (w_e + w_t * aff + w_r * rel) / total
        return topic * gate

    def _embed(self, text: str) -> np.ndarray:
        return self.vector_store._embed(text)

    def _is_active(self, node_id: str) -> bool:
        """节点是否仍参与检索：必须存在，且未被废弃/遗忘。

        检索链路需与 DBA 维护（deprecate/forget）保持一致，避免过期或孤立记忆进入结果。
        """
        node = self.graph.get_node(node_id)
        if node is None:
            return False
        if node.get("deprecated") or node.get("forgotten"):
            return False
        return True

    # ---- 独立单跳时序工具 temporal_lookup ----
    # 定位：独立查询工具，不进入主检索流程。按"时间→事件"反向单跳取共时事实，返回多锚点供上层 LLM 挑选。

    def _tool_is_time_node(self, memory_id: str) -> bool:
        """工具判定时间锚点：th/T+数字 前缀（数据集约定），或 THING 且内容含时间/时期词。"""
        if memory_id.startswith("th"):
            return True
        if len(memory_id) > 1 and memory_id[0] == "T" and memory_id[1:].isdigit():
            return True
        try:
            if self.graph.get_node_type(memory_id) != NodeType.THING:
                return False
        except Exception:
            return False
        content = self.graph.graph.nodes[memory_id].get("content", "")
        return bool(TOOL_TIME_ANCHOR_RE.search(content))

    def _has_reverse_temporal(self, memory_id: str) -> bool:
        """是否为"真时间锚点"：存在反向 TEMPORAL 邻居（有事件锚定到它）。"""
        if memory_id not in self.graph.graph:
            return False
        for nb, rel_type, is_reverse in self.graph.get_neighbors(memory_id):
            if rel_type == RelationType.TEMPORAL and is_reverse:
                return True
        return False

    def temporal_lookup(
        self,
        query: str,
        k_seed: int = 8,
        max_facts: int = 8,
        max_anchors: int = 3,
    ) -> Dict:
        """独立单跳时序工具——**仅做"时间→事件"反向**（主检索器反向权重为 0、做不到的部分）。

        语义匹配到时间锚点，沿 TEMPORAL 边**反向**取共时事件。
        · 不做正向（事件→时间，那是主检索器的活）、不链式扩展、不做目的打分挤占、不跨期漂移。
        · 查询可能命中多个时间锚点（如"三年"可指大专三年/工作三年），**返回全部候选锚点的事实组，
          交由上层 LLM 判断最相关的一个/多个**，而不是硬性消歧。
        · 只返回"真锚点"（带反向 TEMPORAL 邻居）的事实组；无可用锚点时返回空 matches。
        · 查询带时间词时做锚点校验：显式词（上周三）字面校验，模糊词（前几天）与
          人生阶段词（高中/大二）按可接受集合软校验；不匹配即 rejected。
          无时间词的查询不做校验，match_type=fallback。

        Returns:
            {"query": str,
             "matches": [{"time_anchor": {"id","content"},
                          "facts": [{"id","content","from","time_consistent"}...]}...],
             "count": int,
             "match_type": "exact" | "fuzzy" | "fallback" | "rejected",
             # 仅 rejected 时附加
             "rejected": True, "reason": str}

            facts[].time_consistent: True/False/None。None 表示事实里没有时期词、
            无法判定；False 表示事实自带的时期词与锚点完全不相交（疑似 TEMPORAL 边错配）。
        """
        degraded_reason = None
        try:
            hits = self.vector_store.search(query, k=k_seed)  # [(id, score, meta)]
        except Exception as e:
            # 主路径取数失败必须可见：否则调用方无法区分"确实没有"与"检索挂了"
            logger.warning("时序检索向量搜索失败，降级为空结果: %s", e, exc_info=True)
            hits = []
            degraded_reason = "vector_search_failed"
        matched = [(h[0], h[1]) if len(h) >= 2 else (h[0], 1.0) for h in hits]

        # 只定位"时间锚点"（时间推事件型查询的锚必须是时间节点）；跳过废弃/遗忘节点
        time_cands = [m for m in matched if self._is_active(m[0]) and self._tool_is_time_node(m[0])]
        # 过滤真锚点：只有带反向 TEMPORAL 邻居的才是时间锚点（排除误判的"含时间词事件节点"）。
        usable = [m for m in time_cands if self._has_reverse_temporal(m[0])]

        # 拒答与信号：
        #  · 显式日期/时期词（「8月30日」「上周三」）→ 硬校验，锚点必须字面命中；
        #  · 模糊时期词（「前几天」「后来」）→ 软校验，锚点须落在该词的合理时间集合内；
        #  · 人生阶段词（「高中」「大二」）→ 软校验，锚点须为同族阶段词；
        #  · 都没有 → 不校验，退语义最近邻（match_type=fallback）。
        # match_type 显式告知调用方本次是 exact / fuzzy / fallback，避免把回退当成命中。
        rejected = False
        match_type = "fallback"
        reason = None

        q_periods = _explicit_periods(query)
        q_fuzzy = _fuzzy_periods(query)
        q_era = _era_periods(query)
        if q_periods:
            usable = [
                m for m in usable
                if q_periods & _explicit_periods(self.graph.get_content(m[0]) or "")
            ]
            rejected = not usable
            match_type = "rejected" if rejected else "exact"
            if rejected:
                reason = (
                    f"查询含显式时间词 {sorted(q_periods)}，但库中无字面匹配的时间锚点；"
                    "为避免跨期漂移返回空"
                )
        elif q_fuzzy:
            acceptable = tuple({a for _, anchors in q_fuzzy for a in anchors})
            usable = [
                m for m in usable
                if any(a in (self.graph.get_content(m[0]) or "") for a in acceptable)
            ]
            rejected = not usable
            match_type = "rejected" if rejected else "fuzzy"
            if rejected:
                reason = (
                    f"查询含模糊时间词 {[q for q, _ in q_fuzzy]}，其可接受锚点为 "
                    f"{list(acceptable)}，但库中无匹配；为避免漂移返回空"
                )
        elif q_era:
            acceptable_era = _era_acceptable(q_era)
            usable = [
                m for m in usable
                if any(a in (self.graph.get_content(m[0]) or "") for a in acceptable_era)
            ]
            rejected = not usable
            match_type = "rejected" if rejected else "fuzzy"
            if rejected:
                reason = (
                    f"查询含人生阶段词 {q_era}，但库中无同族阶段锚点；为避免漂移返回空"
                )

        matches: List[Dict] = []
        for m in usable[:max_anchors]:
            anchor_id = m[0]
            anchor_content = self.graph.get_content(anchor_id) or ""
            # 时间 → 共时事件（反向，单跳）
            facts: List[Dict] = []
            seen = set([anchor_id])
            # 兜底 TEMPORAL 边错配：事实自带时期词且与锚点完全不相交时打标（不删除，
            # 保留召回、把判断权交给上层）——同区间内挂错事件的情况它抓不到。
            acceptable = _anchor_acceptable_periods(anchor_content)
            for nb, rel_type, is_reverse in self.graph.get_neighbors(anchor_id):
                if rel_type == RelationType.TEMPORAL and is_reverse and nb not in seen:
                    if not self._is_active(nb):
                        continue
                    seen.add(nb)
                    fact_content = self.graph.get_content(nb) or ""
                    fact_periods = _period_literals(fact_content)
                    consistent = _time_consistency(acceptable, fact_content, fact_periods)
                    facts.append({
                        "id": nb, "content": fact_content, "from": anchor_id,
                        "time_consistent": consistent,
                    })
            if max_facts:
                facts = facts[:max_facts]
            matches.append({"time_anchor": {"id": anchor_id, "content": anchor_content}, "facts": facts})

        result = {"query": query, "matches": matches, "count": len(matches),
                  "match_type": match_type}
        if degraded_reason:
            result["degraded_reason"] = degraded_reason
        if rejected:
            result["rejected"] = True
            result["reason"] = reason
        return result

    # ---- 算法主流程 ----

    def retrieve(
        self,
        query: str,
        seed_k: int = 5,
        max_hops: int = 5,
        expand_k: int = None,
        purpose: Optional[List[str]] = None,
        on_stage: StageHook = None,
        max_peak_nodes: Optional[int] = None,
        purpose_blind: bool = False,
        seed_cos_min: Optional[float] = None,
        purpose_frame: Optional[PurposeFrame] = None,
        frame_weights: Tuple[float, float, float] = (0.55, 0.35, 0.10),
        frame_anchor: float = 0.0,
    ) -> Dict:
        """执行完整的目的驱动联想检索

        Args:
            query: 用户查询
            seed_k: 种子数量
            max_hops: 最大跳数
            expand_k: 每轮进入下一跳的候选上限（None / 0 = 不截断，论文 Alg.1 口径）
            purpose: 可选，调用方（主聊天 LLM/agent）注入的目的列表。
                     提供时跳过独立的目的推断（infer_purpose），检索意图由主 LLM
                     在对话上下文理解中给出；None 时退化到系统内部推断。
            on_stage: 可选，阶段观测回调 on_stage(stage, info)。面板「调用测试」靠它把
                      意图识别 / 种子 / 每一跳 / 寻峰逐段展示；None 时零开销。
            max_peak_nodes: 可选，峰值容忍带的输出条数上限（None / 0 = 不限；
                `PEAK_NODES_AUTO`(-1) = 按叙事篇幅预算反推条数）。
                     容忍带是"整轮并集"，在大图上会把读出量顶到全图六成（实测 200 节点
                     → 124 条 / 62%），远超设计区间 5–37。
            purpose_blind: 消融开关（默认 False，行为与改造前逐字一致）。True 时**目的通道
                整体关闭**：不推断目的、种子只走文本、不做目的过滤、组合分不含目的项、
                寻峰判据改用跳转权重均值（与 hop 无关）。仅用于 E4 的 no-purpose 对照。
            seed_cos_min: 可选，**种子阶段的余弦下限**（默认 None = 不过滤，行为不变）。
                为什么需要：种子是全局 top-k，在多主体/大图上会把"别的用户/别的领域"的
                节点直接选进来，后续几十个节点都围绕它扩展（E10-D 实测跨主体混入的主因）。
                给种子加一道绝对下限，比只在扩展阶段过滤更能收住方向。
            purpose_frame: 可选，**结构化目的帧**（`core.purpose_frame.PurposeFrame`）。
                None（默认）时目的只用「目的文本嵌入」这一路，行为与改造前逐字一致；
                提供时目的关联度改为 `余弦 × (w_emb + w_type·类型亲和 + w_rel·关系亲和)`，
                并在**种子重排 / 逐跳过滤 / 组合排序**三处生效。动机见 purpose_frame 模块：
                纯文本嵌入只保留话题、丢掉检索意图（E5 实测三意图节点类型分布 TVD 仅 0.04–0.07）。
            frame_weights: 帧通道的 (w_emb, w_type, w_rel)，内部会归一化；仅 `purpose_frame`
                非 None 时有效。
            frame_anchor: 帧的 `{主体}` 维权重（0–1，默认 0 = 关闭）。>0 时话题相似度取
                `(1-a)·目的余弦 + a·query 余弦`，把类型偏好约束在**当前情节**内，
                避免目的短语把别的情节里同类型的节点拉进来。

        Returns:
            {
                "peak_memories": [(memory_id, content), ...],
                "peak_scores": {memory_id: combined_score, ...},
                "purpose": {"status": str, "purposes": [str]},
                "hop_history": [{"hop": int, "candidates": [...], "mean_score": float}, ...],
                # 真实候选总数（每跳候选并集）与寻峰后实际保留的条数
                "total_candidates": int,
                "peak_count": int,
            }
        """
        # 观测复位（本次 retrieve 的读数；上层从 result 的 peak_band / purpose_pass 取）
        self._band_stats = {}
        self._purpose_stats = []

        # Step 1: 推断状态和目的（可注入：主 LLM 提供则跳过独立推断）
        emit_stage(on_stage, "intent_start", injected=purpose is not None, query=query)
        if purpose_blind:
            # 消融开关（E4 `no-purpose`）：**目的通道整体关闭**——不推断、不做目的种子、
            # 不做目的过滤、组合分不含目的项、寻峰判据改用跳转权重均值。
            # 论文里这一条对应"去掉目的驱动"，必须同时关掉四处，否则残留任一环节
            # 都还带着目的信息（只关过滤/加权会让种子与寻峰仍被目的牵引）。
            purpose_info = {"status": "disabled", "purposes": []}
        elif purpose is not None:
            purpose_info = {"status": "injected", "purposes": list(purpose)}
        else:
            purpose_info = self.inference.infer_purpose(query)
        raw_purposes = purpose_info.get("purposes", []) if isinstance(purpose_info, dict) else []
        if isinstance(raw_purposes, (list, tuple)):
            purposes = [str(p).strip() for p in raw_purposes
                        if isinstance(p, str) and p.strip()]
        else:
            purposes = []
        if not purposes:
            # 目的推断返回空/非法（或注入空列表）：按无目的通道处理（与 purpose_blind
            # 同语义），不嵌入空串、不用零向量参与打分/过滤，避免后续扩展全被阈值滤掉。
            purpose_blind = True
        emit_stage(on_stage, "intent_done", purpose=purpose_info)
        purpose_vec = None if purpose_blind else self.purpose_model.get_purpose_vector(purposes)
        # 结构化帧：None 时整条链路与改造前逐字一致（目的只走文本嵌入这一路）
        frame = None if purpose_blind else purpose_frame
        # 帧的 {主体} 维：只有开启锚点时才需要对 query 原文编码
        query_vec = None
        if frame is not None and frame_anchor > 0:
            query_vec = self._embed(query)

        # Step 2: 向量搜索种子记忆（混合 query text + 目的向量）
        # 种子余弦下限（可选，`seed_cos_min`）：在多主体/大图上，全局 top-k 会把无关主体
        # 直接选进来，后续几十个节点都围绕它扩展（E10-D 实测跨主体混入的主因）。
        # 不足 seed_k 时**不补齐**——宁可少给种子，也不要为凑数引入无关起点。
        def _seed_floor(pairs, *, distance=False):
            # `search*` 返回的是元组（id 在第 0 位、相似度在第 1 位，后续可能还有内容），
            # 故按位取分数、**原样保留元组**，不拆包（拆包会在字段更多时直接报错）。
            #
            # 两个通道的分数**不是同一把尺**：`VectorStore.search()` 返回 FAISS 的
            # 平方 L2 距离（越小越近），`search_by_vector()` 返回真余弦（越大越近）。
            # 阈值 `seed_cos_min` 是余弦，直接拿它比距离会**筛掉最相近的种子**。
            # 归一化向量下 `d = 2 − 2cos`，故按 `cos = 1 − d/2` 换算后再比较。
            if seed_cos_min is None:
                return pairs
            def _cos(r):
                value = float(r[1])
                return 1.0 - max(0.0, value) / 2.0 if distance else value
            return [r for r in pairs if _cos(r) >= seed_cos_min]

        # 论文 Alg.1 第 2 步：M_0 ← TopK VectorSearch(q, k)。
        # 种子**只来自 query 向量**：目的通道的作用在过滤（第 6 步）与排序（第 8 步），
        # 不参与入口选取。此前把一半槽位分给目的向量，会让 M_0 偏离论文口径。
        text_seeds = _seed_floor(
            self.vector_store.search(query, k=seed_k), distance=True)
        purpose_seeds: List[tuple] = []
        seed_ids = []
        for r in text_seeds:
            if r[0] not in seed_ids and self._is_active(r[0]):
                seed_ids.append(r[0])
            if len(seed_ids) >= seed_k:
                break
        # 计算种子轮目的关联度（使用预缓存向量，无 API 调用）
        if purpose_blind:
            seed_scores = np.zeros(len(seed_ids))
        else:
            seed_vectors = self.vector_store.get_content_vectors(seed_ids)
            seed_scores = self.purpose_model.compute_purpose_score_from_vectors(
                seed_vectors, purpose_vec
            )
            if frame is not None:
                seed_q = (self.purpose_model.compute_purpose_score_from_vectors(
                    seed_vectors, query_vec) if query_vec is not None else None)
                seed_scores = self._frame_scores(seed_ids, seed_scores, frame, frame_weights,
                                                 anchor_scores=seed_q, anchor=frame_anchor)
        # 寻峰判据统一取**目的关联度均值**（与跳数无关）：组合分里的跳转项带
        # `decay^hop` 确定性衰减，喂给寻峰会让斜率被衰减主导、峰值判据失真；
        # 且种子轮本就没有跳转项，两者不同尺度不该进同一条斜率序列。
        mu_0 = float(np.mean(seed_scores)) if len(seed_scores) else 0.0
        emit_stage(on_stage, "seeds", ids=seed_ids, mean_score=round(mu_0, 4),
                   text_hits=len(text_seeds), purpose_hits=len(purpose_seeds))

        # 种子轮（hop 0）**不参与寻峰与容忍带**：它是检索入口（M_0），不是联想过程中的一轮。
        # 它的 μ 在「与 query 最相似的 k 条」上计算，与扩展轮（邻居候选）是两个总体，
        # 天然偏高；把它塞进同一条斜率序列会让 peak_index 恒停在 0，容忍带退化为
        # 「允许比种子轮低多少」——实测 μ0−μ1 常超过 δ=0.10，整轮 hop1 被剔除，
        # 输出只剩 5 个种子（E1 76 条中 36 条如此）。M_0 仍**无条件**进输出，
        # 见 `_collect_peak_tolerance`。
        self.peak_finder.reset()

        # Step 3-6: 循环扩展
        current_ids = list(seed_ids)
        seed_contents = self.graph.get_contents(seed_ids)
        hop_history: List[Dict] = [{
            "hop": 0,
            "candidates": [
                {"id": mid, "content": content, "purpose_score": float(s),
                 "combined_score": float(s) * self.purpose_weight_coef}
                for mid, content, s in zip(seed_ids, seed_contents, seed_scores)
            ],
            "mean_score": mu_0,
        }]
        # 跨跳访问集合：只靠"本轮不折返"会让历史节点被重复扩展、重复计分，
        # 把每轮 mu 拉偏（而 mu 正是寻峰依据）
        visited = set(seed_ids)

        for hop in range(1, max_hops + 1):
            # 跳转轴扩展（含可选 PathTracker 动态权重 + 边来源追踪）
            expanded = self.graph.expand_with_trace(current_ids, path_tracker=self.path_tracker)
            # 跨跳去重：剔除历史已访问节点，避免重复扩展、重复计分（mu 正是寻峰依据）。
            # visited 只在节点**真正进入下一跳前沿**后才更新（见下方 current_ids 处）：
            # 本跳被活跃/目的阈值过滤掉的候选不能被永久标记已访问，否则后续跳经另一条边
            # 再次可达时会被错误剔除。
            expanded = {mid: tr for mid, tr in expanded.items() if mid not in visited}

            # 记录路径激活（供 PathTracker 分析）
            if self.path_tracker is not None:
                for seed_id in current_ids:
                    source_type = self.graph.get_node_type(seed_id)
                    if source_type is None:
                        continue
                    for neighbor_id, rel_type, is_reverse in self.graph.get_neighbors(seed_id):
                        if neighbor_id in seed_ids:
                            continue
                        w = get_jump_weight(source_type, rel_type, is_reverse)
                        if w > 0 and neighbor_id in expanded:
                            pk = self.path_tracker.make_path_key(
                                seed_id, neighbor_id, rel_type.value
                            )
                            self.path_tracker.record_activation(pk)
            if not expanded:
                emit_stage(on_stage, "hop", hop=hop, expanded=0, kept=0, stop="无可扩展邻居")
                # 扩展耗尽只是**终止条件**，不是"输出就是当前前沿"：论文定义的输出是
                # 「M_0 ∪ 峰值容忍带内各轮候选」的去重并集（`_collect_peak_tolerance`）。
                # 早期版本在此直接 `result_ids = current_ids`，会把种子轮与所有历史轮
                # 一并丢掉——小图（几百节点）上扩展很快耗尽，最后一个前沿常常只有 1 条，
                # 表现为"PAR 只返回 1 个节点"，与算法定义不符（E3 复现）。
                result_ids = self._collect_peak_tolerance(hop_history, max_peak_nodes)
                break

            # 目的过滤（使用预缓存向量，无 API 调用）；跳过废弃/遗忘节点
            candidate_ids = [mid for mid in expanded.keys() if self._is_active(mid)]
            candidate_contents = self.graph.get_contents(candidate_ids)
            if purpose_blind:
                # 关掉目的通道后没有"目的关联度"可算，过滤器整体失效（等价 τ=0）
                candidate_scores = np.zeros(len(candidate_ids))
            else:
                candidate_vectors = self.vector_store.get_content_vectors(candidate_ids)
                candidate_scores = self.purpose_model.compute_purpose_score_from_vectors(
                    candidate_vectors, purpose_vec
                )
                if frame is not None:
                    # 扩展轮回合的关系项可用：候选是「沿某条边找到的」，边类型本身携带目的信息
                    cand_q = (self.purpose_model.compute_purpose_score_from_vectors(
                        candidate_vectors, query_vec) if query_vec is not None else None)
                    candidate_scores = self._frame_scores(
                        candidate_ids, candidate_scores, frame, frame_weights,
                        rel_types=[expanded[mid]["rel_type"] for mid in candidate_ids],
                        anchor_scores=cand_q, anchor=frame_anchor)

            filtered: Dict[str, Dict] = {}
            # {mem_id: {content, jump_weight, from, rel_type, is_reverse, purpose_score}}
            if purpose_blind:
                hop_threshold = 0.0
            elif (self.purpose_filter_percentile > 0
                  and candidate_scores.size > 0
                  and candidate_scores.size >= self.purpose_filter_min_candidates):
                # 分位点模式（T2）：阈值 = 本跳候选的 q 分位；floor 保留弃权能力。
                pct_thr = float(np.percentile(candidate_scores, self.purpose_filter_percentile))
                hop_threshold = max(pct_thr, float(self.purpose_filter_floor))
            elif self.purpose_filter_sigma > 0 and candidate_scores.size:
                # 相对阈值（T1）：只依赖**本跳候选自身**的分布，与 embedding 尺度无关。
                # 取 μ+kσ 而非分位数，是为了在候选很少（<10 条）时也稳定。
                hop_threshold = float(np.mean(candidate_scores)
                                      + self.purpose_filter_sigma * np.std(candidate_scores))
            else:
                hop_threshold = self._get_hop_threshold(hop)
            for i, mid in enumerate(candidate_ids):
                ps = float(candidate_scores[i])
                trace = expanded[mid]
                rel_type = trace["rel_type"]
                is_rev = trace["is_reverse"]
                if ps < hop_threshold:
                    continue
                jw = trace["weight"]
                filtered[mid] = {
                    "content": candidate_contents[i],
                    "jump_weight": jw,
                    "from": trace["from"],
                    "rel_type": rel_type,
                    "is_reverse": is_rev,
                    "purpose_score": ps,
                }

            # 观测（仅记录，不改判定）：目的过滤的**通过率**此前完全不可见——阈值 0.30 是否像
            # 容忍带那样在窄分布上退化（放过几乎全部 / 或误杀几乎全部），无从判断。有了 in/out
            # 才能为"按场景调参"提供读数。
            self._purpose_stats.append({
                "hop": hop,
                "in": len(candidate_ids),
                "out": len(filtered),
                "thr": round(float(hop_threshold), 4),
            })

            if not filtered:
                emit_stage(on_stage, "hop", hop=hop, expanded=len(expanded), kept=0,
                           stop="目的回归过滤后为空")
                # 同上一处终止分支：过滤为空只说明"不能再往下跳"，输出仍应是
                # M_0 ∪ 已观测各轮的峰值容忍带，而不是只剩当前前沿。
                result_ids = self._collect_peak_tolerance(hop_history, max_peak_nodes)
                break

            # 距离衰减 + 组合得分
            decay = self.distance_decay ** hop
            combined = {}
            for mid, info in filtered.items():
                jw = info["jump_weight"]
                ps = info["purpose_score"]
                combined[mid] = {
                    "id": mid,
                    "content": info["content"],
                    "jump_weight": jw,
                    "purpose_score": ps,
                    "from": info["from"],
                    "rel_type": info["rel_type"],
                    "is_reverse": info["is_reverse"],
                    "combined_score": jw * decay * self.jump_weight_coef
                                      + (0.0 if purpose_blind else ps * self.purpose_weight_coef),
                }

            # 当前轮目的关联度均值（与跳数无关，作为寻峰判据）
            # purpose_blind 下没有目的分，改用**跳转权重均值**：它是边的静态权重，
            # 同样与 hop 无关，不会像 combined_score 那样被 decay^hop 的确定性衰减带偏。
            if purpose_blind:
                mu_hop = float(np.mean([v["jump_weight"] for v in combined.values()]))
            else:
                mu_hop = float(np.mean([v["purpose_score"] for v in combined.values()]))

            # 寻峰判断
            decision = self.peak_finder.add_round(mu_hop)
            emit_stage(on_stage, "hop", hop=hop, expanded=len(expanded), kept=len(combined),
                       mean_score=round(mu_hop, 4), decision=decision,
                       top=_hop_digest(combined))

            hop_history.append({
                "hop": hop,
                "candidates": sorted(
                    combined.values(),
                    key=lambda x: x["combined_score"],
                    reverse=True,
                ),
                "mean_score": mu_hop,
            })

            if decision == "peak_found":
                emit_stage(on_stage, "peak_found", hop=hop, mean_score=round(mu_hop, 4),
                           # peak_index 现在只在扩展轮序列（hop≥1）里编号，故实际跳数需 +1
                           peak_index=self.peak_finder.peak_index,
                           peak_hop=self.peak_finder.peak_index + 1,
                           tolerance=self.peak_finder.peak_tolerance)
                result_ids = self._collect_peak_tolerance(hop_history, max_peak_nodes)
                break

            # 论文 Alg.1 第 5 步：C_h ← Expand(M_{h-1})，本轮过滤后的**全部**候选
            # 都是下一跳的前沿。`expand_k` 只作为可选的显式上限（>0 才截断），
            # 默认不截断——此前默认值等于 seed_k，会让宽跳只能保留 5 个节点继续，
            # 长链在扩展途中被无声切断。
            current_ids = [
                c["id"]
                for c in sorted(
                    combined.values(),
                    key=lambda x: x["combined_score"],
                    reverse=True,
                )
            ]
            if expand_k:
                current_ids = current_ids[:expand_k]
            # 进入下一跳前沿的节点才算“已访问”
            visited.update(current_ids)


        else:
            # 达到 max_hops 仍未找到峰值，用峰值容忍带
            emit_stage(on_stage, "hop", hop=max_hops, stop="达到最大跳数")
            result_ids = self._collect_peak_tolerance(hop_history, max_peak_nodes)

        emit_stage(on_stage, "peak_collected", count=len(result_ids), ids=result_ids)
        return self._build_result(result_ids, purpose_info, hop_history)

    def _collect_peak_tolerance(
        self, hop_history: List[Dict], max_nodes: Optional[int] = None
    ) -> List[str]:
        """输出 M_0 ∪ 峰值容忍带内的扩展轮候选。

        **种子轮（hop 0）无条件进入输出，且不参与寻峰 / 带宽判定**：它是检索入口 M_0，
        不是联想过程的一轮。带宽判据只作用于 hop≥1 的扩展轮：
            μ_hop ≥ peak_mean − δ,  peak_mean = max(μ_1..μ_n)

        为什么要分离（0930 复审）：hop0 的 μ 在「与 query 最相似的 k 条」上计算，与扩展轮
        （邻居候选）是两个总体，天然偏高。早期实现把 hop0 也喂给 PeakFinder，导致
        peak_index 恒停在 0、threshold = μ0 − δ；只要首轮扩展的轮均分比种子轮低过 δ
        （E1 实测 0.087~0.145），整轮候选就被剔除，输出退化为 5 个种子（76 条中 36 条）。
        反向情形同样错误：若某扩展轮反超 μ0 超过 δ，hop0 也会出带，输出连 M_0 都没有。

        无扩展轮（hop_history 只有种子轮）时直接返回 M_0。

        max_nodes 为可选的输出条数上限（None / 0 表示不限）。**必须按 combined_score
        降序截断，不能按收集顺序截断**：容忍带是"整轮并集"，收集顺序是 hop 优先
        （种子轮在最前），直接切片等于只留早期轮，会把后期轮里得分更高的候选一起丢掉。

        按分数截断不会切断 StoryRank 的路径：`select_core_nodes` 回溯 parent 时会把
        被截掉的祖先节点补回分组（见其 `while nid is not None` 分支），故叙事仍成链。
        """
        result_ids: List[str] = []
        seen = set()
        cand_total = 0

        # M_0：无条件保留
        seed_round = hop_history[0] if hop_history else {}
        seed_cands = seed_round.get("candidates") or []
        cand_total += len(seed_cands)
        for c in seed_cands:
            cid = c.get("id", "")
            if cid not in seen:
                seen.add(cid)
                result_ids.append(cid)

        # 扩展轮：只在 hop≥1 之间寻峰 / 比较容忍带
        peak_mean = None
        delta = 0.0
        band_rounds = 0
        if self.peak_finder.history:
            peak_mean = float(self.peak_finder.history[self.peak_finder.peak_index])
            # 带宽解析：绝对（默认，= 0.10，行为不变）/ 相对（ratio>0，随轮均分的观测范围自适应）
            hop_means = [float(h.get("mean_score", 0)) for h in hop_history[1:]]
            delta = resolve_peak_tolerance(
                peak_mean,
                hop_means,
                absolute=self.peak_finder.peak_tolerance,
                ratio=self.peak_tolerance_ratio,
            )
            threshold = peak_mean - delta
            for h in hop_history[1:]:
                mu = float(h.get("mean_score", 0))
                cands = h.get("candidates") or []
                cand_total += len(cands)
                if mu < threshold:
                    continue
                band_rounds += 1
                for c in cands:
                    cid = c.get("id", "")
                    if cid not in seen:
                        seen.add(cid)
                        result_ids.append(cid)
        else:
            for h in hop_history[1:]:
                cand_total += len(h.get("candidates") or [])

        # 观测：把"寻峰到底筛掉了多少"直接记下来。此前只能事后用日志里的 `峰值/候选` 反推，
        # 而线上该比值恒 ≈0.80（几乎不筛）。有了 mode/delta/band_ratio 才能判断相对带宽是否真的
        # 起了作用，也才能为"按场景调参"提供读数。
        self._band_stats = {
            "peak_mean": round(float(peak_mean), 4) if peak_mean is not None else None,
            "delta": round(float(delta), 4),
            "mode": ("相对" if self.peak_tolerance_ratio > 0 else "绝对"),
            "scope": "expanded_only",  # 种子轮不参与带宽判定
            "seed_rounds": 1 if hop_history else 0,
            "rounds_total": len(hop_history),
            "rounds_in_band": band_rounds,
            "cand_total": cand_total,
            "cand_in_band": len(result_ids),
            "band_ratio": round(len(result_ids) / cand_total, 3) if cand_total else 0.0,
        }
        if max_nodes == PEAK_NODES_AUTO:
            max_nodes = self._auto_peak_cap(result_ids)
        if max_nodes and len(result_ids) > max_nodes:
            score: Dict[str, float] = {}
            for h in hop_history:
                for c in h.get("candidates", []):
                    cid = c.get("id", "")
                    cs = c.get("combined_score", 0)
                    if cid not in score or cs > score[cid]:
                        score[cid] = cs
            # 同分时按 id 兜底排序，保证结果可复现
            result_ids.sort(key=lambda cid: (-score.get(cid, 0), cid))
            result_ids = result_ids[:max_nodes]
        return result_ids

    def _auto_peak_cap(self, ids: List[str]) -> int:
        """按**叙事篇幅预算**反推读出条数（精确证据路由用）。

        标定依据：叙事产出与输入长度约 1:1（实测 148 条节点 → 10,543 字 ≈ 71 字/条），
        而篇幅上限是 `_STORY_MAX_CHARS`。让输入字符数 ≈ 预算时，"写满"恰好等于"写完"，
        证据密度最高，也不会撞上"超预算 → 强制压缩重试 → 仍超 → 硬截断"这条链。
        样本取前 40 条（容忍带按轮收集、种子轮在最前）的正文长度，避免全图均值被长尾拉偏。
        **空/缺失正文不计入平均**：它们的长度是 0，混进来会把均值拉低、反而把上限顶到最大值，
        与"控制篇幅"相反。
        """
        lens = [len(c) for c in (self.graph.get_content(nid) or "" for nid in ids[:40]) if c]
        avg = (sum(lens) / len(lens)) if lens else 0.0
        if avg <= 0:
            return 24
        return max(4, min(40, int(_STORY_MAX_CHARS / avg)))

    def _build_result(
        self,
        result_ids: List[str],
        purpose_info: dict,
        hop_history: List[Dict],
    ) -> Dict:
        # 从 hop_history 收集每条的 combined_score
        id_score = {}
        for h in hop_history:
            for c in h.get("candidates", []):
                cid = c.get("id", "")
                cs = c.get("combined_score", 0)
                if cid not in id_score or cs > id_score[cid]:
                    id_score[cid] = cs

        memories = []
        for mid in result_ids:
            if not self._is_active(mid):
                continue
            content = self.graph.get_content(mid)
            if content:
                memories.append((mid, content))

        # 按 combined_score 降序排列（作为 LLM rerank 前的默认排序）
        memories.sort(key=lambda x: id_score.get(x[0], 0), reverse=True)
        # 真实候选总数 = 每跳候选的并集；此前这里写的是 `len(memories)`（**峰值条数**），
        # 被 MCP 当作 `total_matched` 返回，会让调用方误判是否被峰值上限截断。
        candidate_ids = {
            c.get("id")
            for h in hop_history
            for c in (h.get("candidates") or [])
            if c.get("id")
        }
        return {
            "peak_memories": memories,  # [(id, content), ...] 保持向后兼容
            "peak_scores": id_score,    # {id: combined_score} 供 rerank 使用
            "purpose": purpose_info,
            "hop_history": hop_history,
            "total_candidates": len(candidate_ids),
            "peak_count": len(memories),
            # 观测：寻峰带读数 + 目的过滤逐跳通过率，供上层日志/复算使用。
            # 用 getattr 兜底：部分测试/工具用 `__new__` 绕过 `__init__` 构造实例。
            "peak_band": getattr(self, "_band_stats", {}),
            "purpose_pass": getattr(self, "_purpose_stats", []),
        }

    # ---- StoryRank：链路理解 → 故事片段 ----

    @staticmethod
    def _collect_trace_nodes(hop_history: List[Dict]) -> Dict:
        """从 hop_history 提取节点信息与父子关系（树结构）

        Returns:
            {"parent": {child: parent}, "score": {id: combined_score},
             "content": {id: content}, "edge": {child: (rel_type, is_reverse)}}
        """
        parent = {}
        score = {}
        content = {}
        edge = {}
        seen = set()
        for h in hop_history:
            for c in h.get("candidates", []):
                cid = c.get("id")
                if not cid:
                    continue
                # 与 _collect_peak_tolerance / _build_result 同口径：同一节点取最高分
                cs = c.get("combined_score", 0)
                if cid not in score or cs > score[cid]:
                    score[cid] = cs
                content[cid] = c.get("content", "")
                # 节点首次出现时才记录父边；回访（如双向边折返）不更新，避免 parent 成环
                if cid in seen:
                    continue
                seen.add(cid)
                frm = c.get("from")
                if frm is not None:
                    parent[cid] = frm
                    edge[cid] = (c.get("rel_type"), c.get("is_reverse", False))
        return {"parent": parent, "score": score, "content": content, "edge": edge}

    def select_core_nodes(
        self,
        hop_history: List[Dict],
        result_ids: List[str],
    ) -> List[List[str]]:
        """按连通性拆分核心节点组（粗筛）

        每个结果节点沿 from 回溯到种子（根），共享根的结果归为一组；
        组内节点按 hop 顺序（根 → 叶）排列。

        注意：这里返回的是**按根组分块**的顺序；真正交给 StoryRank 的序列由 `_build_path`
        用 `_order_by_level` 重排为全局层次序（先所有根，再所有第二层……），以免某个
        长子树把后面更重要的根推后。

        Returns:
            List[List[str]]：每个元素是一个片段的核心节点 id（从根到叶）
        """
        trace = self._collect_trace_nodes(hop_history)
        parent = trace["parent"]
        score = trace["score"]

        def find_root(nid: str) -> str:
            seen = set()
            while nid in parent and nid not in seen:
                seen.add(nid)
                nid = parent[nid]
            return nid

        # 按根分组结果节点
        groups: Dict[str, List[str]] = {}
        for rid in result_ids:
            if rid not in score:
                continue
            root = find_root(rid)
            groups.setdefault(root, []).append(rid)

        # 回溯收集每个分组的路径节点（结果 → 根），再按 hop 顺序排列（根 → 叶）
        core_groups: List[List[str]] = []
        for _, rids in groups.items():
            core = set()
            for rid in rids:
                nid = rid
                seen_loop = set()
                while nid is not None and nid not in seen_loop:
                    seen_loop.add(nid)
                    core.add(nid)
                    nid = parent.get(nid)
            ordered = []
            seen = set()
            for h in hop_history:
                for c in h.get("candidates", []):
                    cid = c.get("id")
                    if cid in core and cid not in seen:
                        seen.add(cid)
                        ordered.append(cid)
            if ordered:
                core_groups.append(ordered)

        return core_groups

    @staticmethod
    def _order_by_level(group: List[str], parent: Dict[str, str]) -> List[str]:
        """把节点序列重排成**全局层次序**：先所有根，再所有第二层，依此类推。

        为什么不能按"根组"整块排：`select_core_nodes` 交出来的是「根组1 的 hop 序 →
        根组2 的 hop 序」首尾相接。只要某个根组的子树长，**后面那些更重要的根就被整体
        推后**；而 StoryRank 是按这个顺序写的，篇幅预算一紧就只覆盖前缀。

        排序键 = `(层深, 根组首次出现的次序)`，`sorted` 保证稳定 → 同层同根组内保持原有
        相对顺序（即原来的 hop 序），只在「层」与「根组」两个维度上做交错。"根"的判据与
        `select_core_nodes` 一致：沿 parent 回溯到没有父节点的那个节点。
        """
        root_rank: Dict[str, int] = {}

        def root_of(nid: str) -> str:
            seen = set()
            while nid in parent and nid not in seen:
                seen.add(nid)
                nid = parent[nid]
            return nid

        def depth_of(nid: str) -> int:
            depth, seen = 0, set()
            while nid in parent and nid not in seen:
                seen.add(nid)
                nid = parent[nid]
                depth += 1
            return depth

        keyed: List[Tuple[str, int, int]] = []
        for nid in group:
            root = root_of(nid)
            if root not in root_rank:
                root_rank[root] = len(root_rank)
            keyed.append((nid, depth_of(nid), root_rank[root]))
        keyed.sort(key=lambda t: (t[1], t[2]))
        return [t[0] for t in keyed]

    def _build_path(
        self,
        group: List[str],
        hop_history: List[Dict],
    ) -> Dict:
        """把核心节点组构建成 StoryRank 的 path 结构（nodes + edges）"""
        trace = self._collect_trace_nodes(hop_history)
        parent = trace["parent"]
        content = trace["content"]
        edge = trace["edge"]
        score_map = trace.get("score") or {}
        # 全局层次序：先所有根，再所有第二层……（详见 `_order_by_level` 的注释）。
        # 实测依据（剥离选项后）：种子第 1 名的证据节点 n385 在原
        # "根组整块排"下落在 path 第 187 位、累计 14,702 字，而正文只写到 1,793 字 →
        # 该证据在正文里 0 命中；层次序把根提到最前，长子树不再挤掉别的根。
        group = self._order_by_level(group, parent)
        group_set = set(group)

        nodes = []
        for nid in group:
            nt = self.graph.get_node_type(nid)
            nt_val = nt.value if hasattr(nt, "value") else str(nt)
            nodes.append({
                "id": nid,
                "content": content.get(nid) or self.graph.get_content(nid) or "",
                "node_type": nt_val,
                # 记录时间（Unix 毫秒）。仅在调用方开启 render_timestamps 时进入 prompt，
                # 默认不渲染，保证 ALM 侧的叙事文本与既有行为完全一致。
                "timestamp": self.graph.graph.nodes[nid].get("timestamp"),
                # combined_score。唯一用途是 StoryRank JSON 解析失败时**按相关度降级拼接**
                # ——`group` 的顺序是全局层次序而非分数序，兜底必须自己重排。
                # 不进入 prompt（格式化函数只读 id/node_type/content/timestamp）。
                "score": float(score_map.get(nid) or 0.0),
            })

        edges = []
        covered = set()
        for nid in group:
            p = parent.get(nid)
            if p is not None and p in group_set:
                rel_type, is_reverse = edge.get(nid, (None, False))
                rel_val = rel_type.value if hasattr(rel_type, "value") else str(rel_type)
                edges.append({
                    "from": p,
                    "to": nid,
                    "rel_type": rel_val,
                    "is_reverse": is_reverse,
                })
                covered.add((p, nid))

        edges.extend(self._augment_edges_from_graph(group, group_set, covered))

        return {"nodes": nodes, "edges": edges}

    # 补边预算的下限与上限（条）。实际预算随组规模伸缩——**固定预算在大空间里等于
    # 没补**：峰值容忍带可采纳 260+ 个节点（线上实测 峰值=263 / 291），而固定 60
    # 条边在 263 个节点上覆盖率只有 23%。上限 300 是为了不把 StoryRank 的 prompt
    # 灌爆（每条约 30 个字符）。
    _AUGMENT_EDGE_MIN = 60
    _AUGMENT_EDGE_MAX = 300

    # 补边时的关系优先级：**有向**关系是 StoryRank 能铺成链条的语义
    # （因果/时序/偏好/时间/分类），双向关系（场景/社交/属性）只表达并列。
    # 预算不足时优先保留前者——否则被砍掉的恰好是「因果链恢复」所需的那批边。
    _DIRECTIONAL_RELS = ("causal", "sequence", "preference", "temporal", "taxonomic")

    def _augment_edges_from_graph(
        self,
        group: List[str],
        group_set: set,
        covered: set,
    ) -> List[Dict]:
        """把 group 内部真实存在的图边补进 StoryRank 的 path

        为什么必须有这一步：`_collect_trace_nodes` 的 parent 只来自 `hop_history`，
        即**跳转树**的父子关系。而检索停在种子层时（跳=1）根本没有父子关系——线上
        实测该情形占 69.6%，且与图规模强相关（节点 ≤37 的空间 27 次检索 100% 跳=1，
        ≥100 节点的 11 次检索 0% 跳=1；成因见 MemorySpace._effective_seed_k 的
        「小图全量取种子」分支与 MemoryGraph.expand_with_trace 的「不回访」）。

        此时 edges 为空 → StoryRank 收到一堆**无边节点** → 因果链无从表达 →
        「因果链、路径与中间步骤恢复」项连续多轮 0 分。但关系一直在图里，只是
        没被取出来：小图上节点往往已全部进入 group，**根本不需要靠跳转获得关系**。

        只为「两端都在 group 内」的边补，保证不引入本次检索未采纳的节点。
        """
        # 预算 = 平均每个节点补 2 条边（足以让因果链有连续边可依），夹在上下限之间；
        # 再被"组内实际可补的边数"封顶。
        cap = max(self._AUGMENT_EDGE_MIN, min(self._AUGMENT_EDGE_MAX, 2 * len(group)))
        budget = min(cap, max(0, 2 * len(group) - len(covered)))
        if budget <= 0:
            return []

        candidates = []
        seen = set(covered)
        for nid in group:
            for nb, rel_type, is_reverse in self.graph.get_neighbors(nid):
                if nb == nid or nb not in group_set:
                    continue
                # **按真实方向输出**：`get_neighbors` 对同一条边给出两个方向——出边
                # （is_reverse=False）表示 nid→nb，入边（is_reverse=True）表示 nb→nid。
                # 此前硬编码 `from=nid, to=nb, is_reverse=False` 会随遍历顺序把有向边
                # （尤其因果/时序）整条讲反，直接命中「因果链恢复」。
                frm, to = (nb, nid) if is_reverse else (nid, nb)
                # 同一对节点只补一条：任一方向已在跳转树里出现过就跳过。
                # 用"无序对"去重（顺序不敏感），保证两个方向都命中同一判定。
                if (frm, to) in seen or (to, frm) in seen:
                    continue
                seen.add((frm, to))
                rel_val = rel_type.value if hasattr(rel_type, "value") else str(rel_type)
                candidates.append((rel_val, frm, to))

        # 优先级：有向关系在前；同优先级内按 id 排序，保证结果可复现
        candidates.sort(key=lambda x: (x[0] not in self._DIRECTIONAL_RELS, x[1], x[2]))
        return [
            {"from": frm, "to": to, "rel_type": rel_val, "is_reverse": False}
            for rel_val, frm, to in candidates[:budget]
        ]

    def retrieve_with_story(
        self,
        query: str,
        seed_k: int = 5,
        with_response: bool = True,
        max_hops: Optional[int] = None,
        expand_k: Optional[int] = None,
        render_timestamps: bool = False,
        on_stage: StageHook = None,
        purpose: Optional[List[str]] = None,
        condense: bool = False,
        state: bool = False,
        scene: bool = False,
        max_peak_nodes: Optional[int] = None,
        extra_nodes: Optional[List[Dict]] = None,
        story: bool = True,
        purpose_blind: bool = False,
        seed_cos_min: Optional[float] = None,
        purpose_frame: Optional[PurposeFrame] = None,
        frame_weights: Tuple[float, float, float] = (0.55, 0.35, 0.10),
        frame_anchor: float = 0.0,
    ) -> Dict:
        """检索 → 连通性粗筛 → StoryRank 故事化 →（可选）生成回复

        把检索得到的记忆因果链路理解成故事片段，替代原 rerank 的扁平重排序。
        max_hops / expand_k 为 None 时沿用 retrieve() 的默认值。
        render_timestamps 为 True 时把节点记录时间一并交给 StoryRank（MCP 侧使用），
        默认 False 以保持 ALM 侧输出不变。
        purpose: 可选，显式注入的目的列表（透传给 retrieve()，**提供即跳过内部目的推断**，
            调用方须自行保证 purposes 已推断完毕，见 retrieve() 的 purpose 说明）；
            None 时行为与改造前完全一致（内部自行推断）。
        on_stage: 可选阶段观测回调，透传给 retrieve() 并补充故事化两段（面板「调用测试」）。
        max_peak_nodes: 可选，峰值容忍带输出条数上限（透传给 retrieve()，
                含 `PEAK_NODES_AUTO`）；None 时
            与改造前逐字一致。**上限作用在检索侧，早于连通性粗筛**——被截掉的节点
            不再进入 all_nodes，但 `select_core_nodes` 仍会把它们的祖先补回分组，
            故叙事链不缺环（见 _collect_peak_tolerance 说明）。
        extra_nodes: 可选，**不在图中**的额外内容（ALM 文档通道取回的原文摘录），
            形如 {"id","content","node_type","timestamp"}，直接并入 StoryRank 的
            path.nodes，**不进 edges**——它们没有图内关系，文档的"边"是块序，
            已由调用方在取回时用邻块扩展体现。None 时行为与改造前逐字一致。
        """
        retrieve_kwargs: Dict[str, Any] = {"seed_k": seed_k, "on_stage": on_stage}
        if max_hops is not None:
            retrieve_kwargs["max_hops"] = max_hops
        if expand_k is not None:
            retrieve_kwargs["expand_k"] = expand_k
        if purpose is not None:
            retrieve_kwargs["purpose"] = purpose
        if max_peak_nodes:
            retrieve_kwargs["max_peak_nodes"] = max_peak_nodes
        if purpose_blind:
            retrieve_kwargs["purpose_blind"] = True
        if seed_cos_min is not None:
            retrieve_kwargs["seed_cos_min"] = seed_cos_min
        if purpose_frame is not None:
            retrieve_kwargs["purpose_frame"] = purpose_frame
            retrieve_kwargs["frame_weights"] = frame_weights
            if frame_anchor:
                retrieve_kwargs["frame_anchor"] = frame_anchor
        result = self.retrieve(query, **retrieve_kwargs)
        peak_memories = result.get("peak_memories", [])
        hop_history = result.get("hop_history", [])
        result_ids = [mid for mid, _ in peak_memories]

        # 粗筛：按连通性拆分核心节点组
        core_groups = self.select_core_nodes(hop_history, result_ids)

        # 合并所有核心节点（去重、保持 hop 顺序），一次性生成一段完整故事
        all_nodes = []
        seen = set()
        for group in core_groups:
            for nid in group:
                if nid not in seen:
                    seen.add(nid)
                    all_nodes.append(nid)

        emit_stage(on_stage, "core_nodes", groups=len(core_groups), nodes=len(all_nodes))

        stories = []
        story_used = 0
        story_degraded = False
        path_nodes = path_edges = 0
        edge_types: Dict[str, int] = {}
        if all_nodes or extra_nodes:
            path = self._build_path(all_nodes, hop_history) if all_nodes else {"nodes": [], "edges": []}
            # 供 ALM 的 evidence 档渲染「关系边」：把图内路径（nodes+edges）原样回传。
            # **必须在此处快照**——下一行的 extra_nodes 会并入 `path["nodes"]`（文档块没有
            # 图内关系），若拖到那时再取，边就会与不含关系的文档块混在一起。
            # 只有 evidence 档会消费它；story 档不看这个键（多一个键，行为不变）。
            result["path"] = {"nodes": list(path["nodes"]), "edges": list(path["edges"])}
            if extra_nodes:
                # 原文摘录只进 nodes、不进 edges（它们没有图内关系）。
                # 放在图节点**之后**：先交代记忆链路，再补原文证据。
                path["nodes"] = list(path.get("nodes", [])) + list(extra_nodes)
            path_nodes = len(path.get("nodes", []))
            path_edges = len(path.get("edges", []))
            for e in path.get("edges", []):
                key = str(e.get("rel_type") or "-")
                edge_types[key] = edge_types.get(key, 0) + 1
            if story:
                emit_stage(on_stage, "storyrank_start", nodes=len(path.get("nodes", [])),
                           edges=len(path.get("edges", [])))
                out = self.inference.story_rank(query, path, render_timestamps=render_timestamps,
                                                condense=condense, state=state, scene=scene)
                body = out.get("story", "")
                if body:
                    stories.append(body)
                # StoryRank 不再回 id 列表，只回 `used` 计数（理由见
                # InferenceEngine.story_rank 的 Returns）。`discarded_nodes` 随之无法再
                # 由"候选 − 采纳"推出，一并去掉——保留一个恒为空或恒等于候选的字段
                # 比去掉更糟：它会被读成"这批节点全被丢弃"。
                story_used = int(out.get("used") or 0)
                # 降级必须透传：解析失败时 `story` 是按相关度拼接的节点原文，与"合成叙事"
                # 在下游完全是两种东西，而聚合指标看不出差别——线上 7 次降级就是
                # 这样被掩盖的，只能靠 WARNING 行计数才能发现。
                story_degraded = bool(out.get("degraded"))
                emit_stage(on_stage, "storyrank_done", used=story_used, story=body,
                           degraded=story_degraded)

        result["stories"] = stories
        result["story_used"] = story_used
        result["story_degraded"] = story_degraded
        # 实际送入 StoryRank 的点/边数量（**只记计数，不记正文**）。这是「因果链、
        # 路径与中间步骤恢复」的判决依据：边数为 0 或远小于节点数，说明 StoryRank
        # 拿到的是一堆孤立节点，规则 4「只有边类型为 CAUSAL 的两点之间才写成因果」
        # 无从触发。
        result["path_nodes"] = path_nodes
        result["path_edges"] = path_edges
        # 送入 StoryRank 的边**类型构成**（同样只有计数）。仅知道边数不够用：边数达标
        # 但全是被动关系（scenario/social/attribute）时，规则 4 要的因果链依然无从表达
        # ——这是"补边补了很多、因果链恢复仍为 0"的必要观测。
        result["path_edge_types"] = edge_types

        # 生成回复：聊天 LLM 只接收干净故事，替代 [id] content 列举
        if with_response:
            context_items = [f"[记忆片段] {s}" for s in stories]
            result["response"] = self.inference.generate_response(query, context_items)
        return result
