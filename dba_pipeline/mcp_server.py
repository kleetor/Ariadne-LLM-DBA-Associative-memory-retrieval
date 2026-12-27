# SPDX-License-Identifier: AGPL-3.0-only

"""
DBA MCP Server

将 DBA 记忆图谱系统封装为标准 MCP (Model Context Protocol) Server，
任何遵循 MCP 的 LLM Agent 均可通过 stdio 或 SSE 调用。

Usage:
    # 本地 stdio 模式（Agent 直接调用）
    python -m dba_pipeline.mcp_server --yaml your_memory_graph.yaml

    # SSE 网络模式（远程 Agent 调用）
    python -m dba_pipeline.mcp_server --yaml your_memory_graph.yaml --sse --port 8766

依赖:
    pip install mcp
"""

import os

# 避免 torch 与 FAISS 的 OpenMP 运行时冲突导致进程 Aborted
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import logging
import math
import sys
import tempfile
import threading
import time
import uuid
import yaml
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

# Allow running as module
# Package installed via pip

from dba_pipeline.graph.memory_graph import MemoryGraph
from dba_pipeline.core.purpose_frame import compile_frame, frame_from_spec
from dba_pipeline.graph.review import find_duplicate_candidates
from dba_pipeline.kwindex import KeywordIndex, truncate_for_return
from dba_pipeline.loader import load_graph, load_into
from dba_pipeline.core.jump_axis import NodeType, RelationType, get_jump_weight
from dba_pipeline.core.path_tracker import PathTracker
from dba_pipeline.source_store import (
    default_source_dir, list_batches, load_batch, render_batch_text, source_store_enabled,
)
from dba_pipeline.extraction.review_scheduler import IdleReviewScheduler, ReviewConfig
from dba_pipeline import envfile, filelock, graphlib, oplog
from dba_pipeline import params as params_mod
from dba_pipeline.llm.provider import thinking_kwargs
from dba_pipeline import webauth
from dba_pipeline.viz import logbus

# ---- 可选 DBA 管线导入 ----
try:
    from dba_pipeline.extraction.dba import MemoryDBA
    from dba_pipeline.extraction.graph_builder import GraphBuilder
    from dba_pipeline.embedding.store import VectorStore, OpenAIEmbeddings, LocalEmbeddings
    from langchain_openai import ChatOpenAI
    HAS_DBA = True
except ImportError:
    HAS_DBA = False

# ---- MCP SDK imports (需要 pip install mcp) ----
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import (
        Tool, ListToolsResult, CallToolResult, TextContent,
        PaginatedRequestParams, CallToolRequestParams,
    )
    HAS_MCP = True
except ImportError:
    HAS_MCP = False


NODE_TYPES = {t.value.upper(): t for t in NodeType}
REL_TYPES = {t.value: t for t in RelationType}

# 单次对话输入的最大字符数（防止异常输入打爆 LLM token / 缓冲内存）
MAX_CONVERSATION_LENGTH = 20000
# 人工干预（dba_intervene update_node）允许的正文上限：与对话同量级，防止把
# 超大文本固化进图（每次 to_dict / yaml.dump / 检索响应都会被拖累）
MAX_NODE_CONTENT_LENGTH = 20000

# 关键词检索（dba_query_knowledge）：返回单条截断长度、默认/最大返回条数
NOTE_TEXT_LIMIT = 1200
NOTE_TOP_K = 8
NOTE_MAX_TOP_K = 50

# inspect_graph 的返回体积上限：hub 节点可能有几千条边，逐条返回邻居正文会把
# 整张图塞进一次工具响应（也是把私有内容交给调用方的放大器）。
INSPECT_MAX_NEIGHBORS = 80
INSPECT_MAX_EDGES = 200
INSPECT_TEXT_LIMIT = 400

# review_graph 的孤立节点返回上限：孤立节点可能成千上万，整份返回会把
# 工具响应撑爆（调用方真正需要的只是"有没有、大概多少"）。
REVIEW_MAX_ISOLATED = 100


def _write_text_atomic(path: Path, text: str) -> None:
    """原子写文本（checkpoint 快照用）：先写临时文件再 os.replace。

    快照目录后续会被「恢复图谱」读回来，普通 open("w") 中途崩溃会留下半截
    YAML/JSON——恢复时才发现，且现场已不可复现。
    """
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# 目的帧三通道默认权重（内容嵌入 / 节点类型 / 关系类型），与 retriever 默认一致
DEFAULT_FRAME_WEIGHTS = (0.55, 0.35, 0.10)


def _parse_frame_weights(raw: Optional[str]) -> tuple:
    """解析 `ARIADNE_MCP_FRAME_WEIGHTS`（形如 "0.55,0.35,0.10"）。

    三通道权重在 retriever 内部会归一化，这里只做合法性校验：必须是 3 个非负浮点数
    且和大于 0。任何非法值都退回默认，并在日志里告警——宁可默认，不要静默错配。
    也接受分号分隔，方便从面板/文档直接粘贴。
    """
    if not raw or not raw.strip():
        return DEFAULT_FRAME_WEIGHTS
    parts = [p.strip() for p in raw.replace(";", ",").split(",")]
    try:
        if len(parts) != 3:
            raise ValueError("需要 3 个值")
        values = tuple(float(p) for p in parts)
        if any(not math.isfinite(v) for v in values):
            raise ValueError("权重必须是有限数值")
        if any(v < 0 for v in values) or sum(values) <= 0:
            raise ValueError("权重必须非负且和大于 0")
    except ValueError as e:
        logging.getLogger("mcp").warning(
            "ARIADNE_MCP_FRAME_WEIGHTS=%r 非法（%s），改用默认 %s", raw, e,
            DEFAULT_FRAME_WEIGHTS,
        )
        return DEFAULT_FRAME_WEIGHTS
    return values


# 目的帧「时段」维的默认强度：0 表示只用目的短语向量（改造前行为）
DEFAULT_FRAME_ANCHOR = 0.0


def _parse_frame_anchor(raw: Optional[str]) -> float:
    """解析 `ARIADNE_MCP_FRAME_ANCHOR`（0~1）。

    取值是 query 原文余弦在话题相似里的占比：0 = 关闭，0.4 表示
    `0.6·目的余弦 + 0.4·query 余弦`。大于 0 时检索会多编码一次 query。
    非法值告警并退回 0，避免"看起来开了、实际没开"。
    """
    if not raw or not raw.strip():
        return DEFAULT_FRAME_ANCHOR
    try:
        value = float(raw.strip())
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("需要 [0,1] 内的有限数值")
    except ValueError as e:
        logging.getLogger("mcp").warning(
            "ARIADNE_MCP_FRAME_ANCHOR=%r 非法（%s），改用默认 %s",
            raw, e, DEFAULT_FRAME_ANCHOR,
        )
        return DEFAULT_FRAME_ANCHOR
    return value


class DBAServer:
    """DBA 核心逻辑，与 MCP 协议层解耦"""

    def __init__(self, graph: MemoryGraph, yaml_path: str = None,
                 dba=None, scheduler=None, retriever=None, vector_store=None,
                 lock=None, params_path: str = None, reranker=None):
        self.graph = graph
        self.yaml_path = yaml_path
        self.dba = dba          # 可选: MemoryDBA 实例
        self.scheduler = scheduler  # 可选: MaintenanceScheduler 实例
        self.retriever = retriever  # 可选: PurposeDrivenRetriever 实例（完整 P 链路）
        self.vector_store = vector_store  # 可选: VectorStore（人工干预时同步向量）
        self.reranker = reranker  # 可选: 知识层重排器；None 表示不重排
        # 知识层倒排索引：纯内存投影，图变了就置脏、查询前重建。
        self._kw_index = KeywordIndex()
        self._kw_dirty = True
        # 可重入锁，与 GraphBuilder 共享，串行化 graph 修改与 YAML 写回
        self._lock = lock if lock is not None else threading.RLock()
        # 运行期「图谱切换」与「检索」互斥锁：切换会 clear_vectors + 全量重建，
        # 若与在途检索并发，检索会读到被清空/半重建的向量集。加锁顺序固定为
        # _runtime_lock → _lock，避免死锁。
        self._runtime_lock = threading.RLock()
        # 跨进程写锁：与 WebUI 面板共用同一把 <yaml>.lock，串行化「读-改-写」；
        # 维护可能耗时较长（LLM 调用），故 MCP 侧等待上限放宽到 5 分钟。
        self._file_lock = filelock.FileLock(filelock.lock_path_for(yaml_path)) if yaml_path else None
        self._file_lock_timeout = 300.0
        # 记录上次读到的 YAML mtime，用于检测其它进程（面板）的写入
        self._last_yaml_mtime = self._yaml_mtime()
        # 向量库已对齐到的 YAML mtime（0 表示尚未对齐，首次访问会补做一次）
        self._vector_mtime = 0
        # 巡检工具级互斥：避免两次巡检并发产出重复建议（非阻塞获取）。
        # 用 RLock：空闲巡检会在**整个巡检期间**持锁，然后调用 review_graph()，
        # 而 review_graph 自己也会获取这把锁——同一线程重入必须放行，否则体检结果
        # 会被静默替换成"已有一次巡检正在进行"的错误字典。跨线程仍互斥。
        self._review_running = threading.RLock()
        # 活动追踪：空闲巡检据此判断"现在是不是没人用"，以及巡检中途要不要让路
        self._last_activity = time.time()
        self._activity_lock = threading.Lock()
        self._next_node_id = self._compute_next_id()
        # 运行时检索参数（权重矩阵 / 种子 / 目的回归）：与 WebUI 面板共享同一份 YAML，
        # 面板改完落盘，这里按 mtime 检测并就地生效（无需重启）。
        self.params_path = params_path or (
            params_mod.params_path_for(yaml_path) if yaml_path else None
        )
        self._params_mtime = 0
        self.params = params_mod.default_params()
        # 结构化目的帧（论文 E11）：默认关闭，行为与改造前一致；
        # 开启后从推断出的 purposes 编译 PurposeFrame，并在检索时生效。
        self.purpose_frame_enabled = os.environ.get(
            "ARIADNE_MCP_PURPOSE_FRAME", "0"
        ).strip().lower() in ("1", "true", "yes", "on")
        # 帧三通道权重（仅 purpose_frame 生效时使用）；非法值已在解析时退回默认。
        self.frame_weights = _parse_frame_weights(
            os.environ.get("ARIADNE_MCP_FRAME_WEIGHTS")
        )
        # 帧「时段」维强度（0 = 关闭，只用目的短语向量）
        self.frame_anchor = _parse_frame_anchor(
            os.environ.get("ARIADNE_MCP_FRAME_ANCHOR")
        )
        # 首峰即停（论文 Limitations 记录的已知偏差）：默认关闭，保持与论文主表一致。
        # 开启后首次显著下降即停，不再进入 patience 计时。
        self.first_peak_enabled = _env_flag("ARIADNE_MCP_FIRST_PEAK")
        if self.first_peak_enabled and self.retriever is not None:
            self.retriever.peak_finder.first_peak = True
        self.reload_params(force=True)

    # ---- 跨进程一致性 ----

    def _yaml_mtime(self) -> int:
        """YAML 文件 mtime（纳秒）；不存在时返回 0"""
        if not self.yaml_path:
            return 0
        try:
            return os.stat(self.yaml_path).st_mtime_ns
        except OSError:
            return 0

    def _reload_if_changed(self) -> bool:
        """若 YAML 被其它进程（如 WebUI 面板）改动，则**就地**重载。

        必须就地重载：GraphBuilder / Retriever 等组件持有同一个 MemoryGraph
        实例，若是新建实例再赋值，它们仍指向旧对象，重载等于没做。

        返回是否发生了重载；重载失败会抛异常——写路径据此中止，避免拿旧数据
        覆盖磁盘上的最新内容。
        """
        if not self.yaml_path:
            return False
        mtime = self._yaml_mtime()
        if mtime == self._last_yaml_mtime:
            return False
        with self._lock:
            load_into(self.graph, self.yaml_path)
            self._next_node_id = self._compute_next_id()
            self._last_yaml_mtime = mtime
            self._kw_dirty = True
        logging.getLogger("mcp").info("检测到外部改动，已重载 YAML: %s", self.yaml_path)
        return True

    def _graph_contents(self) -> dict:
        """图谱中「有内容」节点的 {id: content} 快照（向量库期望集）。"""
        with self._lock:
            return {
                nid: (d.get("content") or "")
                for nid, d in self.graph.graph.nodes(data=True)
                if (d.get("content") or "").strip()
            }

    def reconcile_vectors(self, force: bool = False) -> dict:
        """把向量库对齐到当前磁盘图谱（补增 / 更新变更 / 删除多余）。

        WebUI 面板只写 YAML、不碰向量库，因此这里以**图谱为权威**做对账，
        保证面板的增删改能进入/退出向量检索。仅当 YAML 自上次对齐后发生变化
        才真正执行（一次 os.stat 的代价）。
        """
        if self.vector_store is None:
            self._reload_if_changed()
            return {"skipped": True, "reason": "no vector store"}
        mtime = self._yaml_mtime()
        if not force and mtime and mtime == self._vector_mtime:
            return {"changed": False}
        self._reload_if_changed()
        # 必须记录**本次对账快照对应的** mtime（内存图加载时的 mtime），不能用对账
        # 完成后的新 mtime：嵌入期间若有并发写入，新 mtime 会被误记为“已对齐”，
        # 下次直接跳过而永久漏掉这次外部改动。
        snapshot_mtime = self._last_yaml_mtime
        desired = self._graph_contents()
        if not desired:
            # 图谱为空（如 --yaml 指错）时不清空既有向量，避免误删索引
            logging.getLogger("mcp").warning("图谱为空，跳过向量同步（不清空既有向量库）")
            self._vector_mtime = snapshot_mtime
            return {"skipped": True, "reason": "empty graph"}
        stats = self.vector_store.reconcile(desired)
        self._vector_mtime = snapshot_mtime
        if stats.get("added") or stats.get("updated") or stats.get("removed"):
            logging.getLogger("mcp").info(
                "向量库已对齐图谱: +%s ~%s -%s",
                stats.get("added"), stats.get("updated"), stats.get("removed"),
            )
        return stats

    def _refresh_before_read(self) -> None:
        """读取前对齐（重载图谱 + 同步向量 + 加载参数）；失败只告警，不阻断读取。"""
        try:
            self.reconcile_vectors()
        except Exception as e:
            logging.getLogger("mcp").warning("读取前同步失败（沿用现有索引）: %s", e)
        self._load_params_if_changed()  # 面板调参后，下一次检索即用新参数

    def _refresh_graph_only(self) -> None:
        """仅重载图谱（不触发嵌入），用于让统计/巡检与面板编辑保持一致。"""
        try:
            self._reload_if_changed()
        except Exception as e:
            logging.getLogger("mcp").warning("重载图谱失败（沿用现有内存图）: %s", e)

    # ---- 图谱切换（由面板通过共享指针文件请求）----

    def switch_graph(self, new_path: str) -> dict:
        """切换到另一份图谱，并**全量重建**向量索引。

        同目录约束：auth.json / .ariadne_secret / 日志 / retrieval_params.yaml 都是
        按图谱目录取的，跨目录切换会连带换掉登录凭据与参数文件，故只允许同目录。

        切换用 :func:`load_into` **就地**重载，而不是新建 MemoryGraph 再赋值——
        ``dba`` / ``retriever`` / ``graph_builder`` 都持有同一个 graph 实例的引用，
        换对象会让它们继续指向旧图。

        先解析校验、成功才动状态：失败时原图谱与向量库保持不变。
        """
        target = os.path.abspath(new_path)
        if os.path.dirname(target) != graphlib.graph_dir(self.yaml_path):
            raise ValueError("只能切换到同一目录下的图谱（凭据 / 日志 / 参数按目录共享）")
        if not os.path.isfile(target):
            raise ValueError(f"图谱不存在: {os.path.basename(target)}")
        if os.path.abspath(self.yaml_path or "") == target:
            return {"changed": False, "reason": "已经是当前图谱",
                    "nodes": self.graph.node_count, "edges": self.graph.edge_count,
                    "vector": {"rebuilt": False}}

        # 切图前必须把调度器缓冲里的会话落库：缓冲是**纯文本、没有图归属**，
        # 切图后再 flush 会把旧图的内容建到新图上（静默串图）。
        if self.scheduler is not None and self.scheduler.buffer_size:
            self.scheduler.flush_now()
            deadline = time.monotonic() + self._file_lock_timeout
            while time.monotonic() < deadline:
                if not self.scheduler.is_flushing and not self.scheduler.buffer_size:
                    break
                time.sleep(0.2)
            else:
                raise ValueError(
                    "切换前仍有待维护的会话缓冲未落库，已中止切换（避免串图），请稍后重试"
                )

        load_graph(target)          # 先校验可解析，失败不触碰现状
        started = time.perf_counter()

        # 与在途检索互斥：切换期间会清空并全量重建向量索引，检索不能看到中间态
        with self._runtime_lock:
            with self._lock:
                # 收尾复查：等待期间可能又有新会话入队并触发新一轮 flush。
                # 只要此刻仍有缓冲或维护在跑，就中止本次切换——否则这一轮维护会
                # 落到新图上。剩余竞态窗口是「检查通过后、load_into 前」的微秒级，
                # 彻底消除需要调度器支持"切图暂停"（已列入后续可选项）。
                if self.scheduler is not None and (
                    self.scheduler.is_flushing or self.scheduler.buffer_size
                ):
                    raise ValueError(
                        "切换前又有待维护的会话进入缓冲，已中止切换（避免串图），请稍后重试"
                    )
                load_into(self.graph, target)
                self.yaml_path = target
                self._file_lock = filelock.FileLock(
                    filelock.lock_path_for(target), timeout=self._file_lock_timeout
                )
                snapshot_mtime = self._yaml_mtime()
                self._last_yaml_mtime = snapshot_mtime
                self._next_node_id = self._compute_next_id()
                self._vector_mtime = 0
                self._kw_dirty = True

            vector_stats = {"rebuilt": False}
            if self.vector_store is not None:
                desired = self._graph_contents()
                # 换图后旧向量与新图毫无关系：**即使新图是空的也要先清空**。
                # 这与 `reconcile_vectors` 的"空图不清空"不同——那里是防止
                # --yaml 指错时误删索引；这里是用户明确的切图动作，保留旧图的
                # 向量只会让索引与当前图谱不一致（空图谱也会"继承"上一张图的索引）。
                self.vector_store.clear_vectors()
                if desired:
                    vector_stats = dict(self.vector_store.reconcile(desired))
                    vector_stats["rebuilt"] = True
                else:
                    vector_stats = {"rebuilt": True, "reason": "新图谱为空，已清空向量索引"}
                # 记录重建**所依据的图谱快照** mtime；重建期间若有外部写入，
                # 下次读取仍能检测到不一致并重载/对账（不能用完成后的新 mtime）。
                self._vector_mtime = snapshot_mtime

        return {
            "changed": True,
            "yaml_path": target,
            "nodes": self.graph.node_count,
            "edges": self.graph.edge_count,
            "vector": vector_stats,
            "seconds": round(time.perf_counter() - started, 2),
        }

    # ---- 运行时参数（权重矩阵 / 种子 / 目的回归）----

    def _params_file_mtime(self) -> int:
        """参数文件 mtime（纳秒）；不存在时返回 0"""
        if not self.params_path:
            return 0
        try:
            return os.stat(self.params_path).st_mtime_ns
        except OSError:
            return 0

    def reload_params(self, force: bool = False) -> bool:
        """读取参数文件并就地生效（权重矩阵 + retriever 系数）。返回是否重新加载。"""
        if not self.params_path:
            return False
        mtime = self._params_file_mtime()
        if not force and mtime == self._params_mtime:
            return False
        loaded = params_mod.load(self.params_path)
        stats = params_mod.apply(loaded, retriever=self.retriever)
        self.params = loaded
        self._params_mtime = mtime
        if force or stats.get("weights") or stats.get("retriever"):
            logging.getLogger("mcp").info(
                "已加载检索参数: 权重改动=%s 打分系数改动=%s（%s）",
                stats.get("weights"), stats.get("retriever"), self.params_path,
            )
        return True

    def _load_params_if_changed(self) -> None:
        """按 mtime 检测参数变更；失败只告警（退回默认值），不影响主流程。"""
        try:
            self.reload_params()
        except Exception as e:
            logging.getLogger("mcp").warning("加载检索参数失败（沿用现有参数）: %s", e)

    def set_params(self, patch: dict) -> dict:
        """合并并落盘参数（供 dba_intervene(action=set_params) 与面板共用同一份文件）。

        走 ``params_mod.update``：在跨进程文件锁内完成「读-改-写」，因此与面板
        同时调参也各自基于锁内最新版本合并，不会互相覆盖。
        """
        if not self.params_path:
            return {"error": "未配置参数文件路径"}
        saved = params_mod.update(self.params_path, patch or {})
        stats = params_mod.apply(saved, retriever=self.retriever)
        self.params = saved
        self._params_mtime = self._params_file_mtime()
        logging.getLogger("mcp").info("检索参数已更新: %s", stats)
        return {"path": self.params_path, "applied": stats, "params": saved}

    @contextmanager
    def write_guard(self):
        """写临界区：运行期锁 → 跨进程文件锁 → 重载外部改动并同步向量 → 执行写操作。

        所有会落盘的操作都必须包在这里，否则会被其它进程的写入覆盖（丢失更新）。
        同时必须先取 `_runtime_lock`：`switch_graph` 持该锁原地换图并清空重建向量，
        若写路径只取文件锁，切图后写操作会落到新图/污染新图向量。
        加锁顺序与其它路径一致：`_runtime_lock → 文件锁 → _lock`。
        """
        with self._runtime_lock:
            if self._file_lock is None:
                self.reconcile_vectors()
                self._load_params_if_changed()
                yield
                return
            with self._file_lock.hold(timeout=self._file_lock_timeout):
                self.reconcile_vectors()
                self._load_params_if_changed()
                yield

    # ---- 序列化 ----

    def _save(self):
        """原子写回 YAML：先写临时文件再替换，避免崩溃损坏主文件"""
        if not self.yaml_path:
            return
        with self._lock:
            data = self.graph.to_dict()
            dir_name = os.path.dirname(os.path.abspath(self.yaml_path)) or "."
            fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
                os.replace(tmp_path, self.yaml_path)
                self._kw_dirty = True
            except Exception:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                raise
            self._last_yaml_mtime = self._yaml_mtime()  # 自己的写入不算「外部改动」
            # 注意：这里**不**更新 _vector_mtime。写路径虽然大多自行同步了向量
            # （intervene / GraphBuilder），但删除等路径未必；留待下次对账时以图谱
            # 为权威做一次 diff（无差异时开销极小），可自愈任何遗漏。

    def _semantic_duplicate_hint(self, content: str) -> Optional[dict]:
        """语义疑似重复提示（仅提示，不阻断创建）。

        人工路径原先直接 add_node，完全不走去重，实测产生过重复 person 节点
        （txt 的 n25/n27）。这里复用 DBA 维护路径同一套 `_find_duplicate`
        （FAISS top-3 + 余弦阈值），但**不据此拒绝**：日期锚点这类短内容在向量
        空间里彼此高度相似，按余弦拒绝会挡住合法的新锚点。
        """
        builder = getattr(self.dba, "builder", None)
        if builder is None:
            return None
        try:
            dup_id = builder._find_duplicate(content)
        except Exception as e:
            logging.warning(f"人工建节点语义去重检查失败，按不重复处理: {e}")
            return None
        if not dup_id:
            return None
        return {
            "duplicate_of": dup_id,
            "existing_content": (self.graph.get_node(dup_id) or {}).get("content", ""),
            "message": (f"该内容与已有节点 {dup_id} 语义高度相似，请确认是否应当改用 "
                        "update_node 更新既有节点，而不是新建。"),
        }

    def _compute_next_id(self) -> int:
        max_id = 0
        for nid in self.graph.graph.nodes():
            try:
                num = int(nid[1:])
                if num > max_id:
                    max_id = num
            except (ValueError, IndexError):
                pass
        return max_id + 1

    # ---- Tool Handlers ----

    def add_conversation(self, conversation: str) -> dict:
        """追加对话文本，若 DBA 管线已接入则维护图谱"""
        if not conversation or len(conversation) > MAX_CONVERSATION_LENGTH:
            return {"error": f"conversation 长度必须在 1~{MAX_CONVERSATION_LENGTH} 字符之间"}
        # P0: 优先走调度器批量累积（多轮合并为一次 LLM 维护），降低 token
        if self.scheduler:
            self.scheduler.on_conversation(conversation)
            return {
                "queued": True,
                "buffered": self.scheduler.buffer_size,
                "message": "conversation queued for batched maintenance",
            }
        if self.dba:
            try:
                # 跨进程写临界区：先重载面板等外部改动，再抽取落盘，避免相互覆盖
                with self.write_guard():
                    # 无外部时间戳来源，按「实际落库时刻」注入（Unix 毫秒）
                    ts = int(time.time() * 1000)
                    result = self.dba.maintain(conversation, timestamp=ts)
                    # triage 判 SKIP、抽取空产出（no_ops/no_create）时内容原本被直接
                    # 丢弃（MCP 没有 ALM 的文档通道）。补一步原文兜底，保证
                    # 「已存储且可检索」——与 ALM 的三态兜底判定同口径。
                    fallback = self.dba.needs_raw_fallback(result)
                    if fallback:
                        raw_ids = self.dba.store_raw(conversation, timestamp=ts)
                        result.setdefault("result", {}).setdefault("created_ids", []).extend(raw_ids)
                    self._save()
                out = {
                    "maintained": True,
                    "nodes_created": len(result.get("result", {}).get("created_ids", [])),
                    "stats": {
                        k: v for k, v in self.dba.builder.stats.items()
                        if isinstance(v, (int, float))
                    },
                }
                # evidence 产出情况（开启时才有）：用于区分"LLM 主动留空"与"被子串校验拦掉"
                if result.get("evidence_stats") is not None:
                    out["evidence_stats"] = result["evidence_stats"]
                # 原文兜底的触发原因（triage / no_ops / no_create / create_rejected）：
                # 静默兜底必须可观测
                if fallback:
                    out["fallback_reason"] = fallback
                # 批次标识（开启原文存储时才有）：用于事后调 dba_review_sources 核对这一批
                if result.get("batch_id"):
                    out["batch_id"] = result["batch_id"]
                return out
            except Exception as e:
                return {
                    "maintained": False,
                    "error": str(e),
                    "conversation_length": len(conversation),
                }
        return {
            "maintained": False,
            "error": "DBA pipeline not wired",
        }

    def _story_kwargs(self, query: str) -> dict:
        """两条检索工具共用的运行时参数（与面板 retrieval_params.yaml 同源）。

        除 seed / hop / expand 外，还透传两个新参数：
        - `max_peak_nodes`：峰值带输出上限（0 → None，不限制）；
        - `seed_cos_min`：种子余弦下限（0 → None，不设下限）。

        开启 `ARIADNE_MCP_PURPOSE_FRAME=1` 时，走两个**独立调用**：
        1. `infer_purpose` 推断 purposes；2. `infer_frame` 把 purposes 编译成结构化帧。
        两步分开是因为「用户想做什么」与「该偏向哪类内容」不是同一次生成；帧编译失败
        时退回线索词词典。显式注入 purpose 会跳过检索器内部推断，但不会跳过帧编译。
        帧的三通道权重与「时段」强度分别来自 `ARIADNE_MCP_FRAME_WEIGHTS` /
        `ARIADNE_MCP_FRAME_ANCHOR`。
        """
        rp = self.params.get("retrieval", {})
        kwargs = {
            "seed_k": int(rp.get("seed_k", 5)),
            "max_hops": int(rp.get("max_hops", 5)),
            "expand_k": (int(rp.get("expand_k", 0)) or None),
            "max_peak_nodes": (int(rp.get("max_peak_nodes", 0)) or None),
            "seed_cos_min": (float(rp.get("seed_cos_min", 0.0)) or None),
        }
        if self.purpose_frame_enabled and self.retriever is not None:
            info = {}
            try:
                info = self.retriever.inference.infer_purpose(query)
                purposes = list(info.get("purposes") or []) if isinstance(info, dict) else []
            except Exception as e:
                logging.getLogger("mcp").warning(
                    "结构化目的帧推断失败，退回默认目的向量: %s", e
                )
                purposes = []
            purposes = [str(p).strip() for p in purposes
                        if isinstance(p, str) and str(p).strip()]
            if purposes:
                spec = {}
                try:
                    spec = self.retriever.inference.infer_frame(purposes)
                except Exception as e:
                    logging.getLogger("mcp").warning(
                        "帧编译失败，退回线索词词典: %s", e
                    )
                frame = frame_from_spec(spec)
                if not (frame.types or frame.relations):
                    frame = compile_frame(purposes)
                kwargs["purpose"] = purposes
                kwargs["purpose_frame"] = frame
                kwargs["frame_weights"] = self.frame_weights
                if self.frame_anchor > 0:
                    kwargs["frame_anchor"] = self.frame_anchor
        return kwargs

    def _prefetch_purpose_kwargs(self, query: str, kwargs: dict) -> dict:
        """即使未开目的帧，也在取图锁前完成目的推断并注入，避免持锁调用 LLM。

        `_story_kwargs` 在帧关闭时不推断目的（保持既有默认路径参数形状）；
        query_memory / run_chain_trace 在进入 `_lock` 前调用本方法补齐。
        """
        if "purpose" in kwargs or self.retriever is None:
            return kwargs
        try:
            info = self.retriever.inference.infer_purpose(query)
            raw = info.get("purposes") if isinstance(info, dict) else None
            purposes = (
                [str(p).strip() for p in raw if isinstance(p, str) and str(p).strip()]
                if isinstance(raw, (list, tuple)) else []
            )
        except Exception as e:
            logging.getLogger("mcp").warning(
                "目的推断失败（按无目的通道处理）: %s", e
            )
            purposes = []
        # 即使为空也注入（空列表会让检索器按无目的通道处理），避免锁内再次推断
        kwargs["purpose"] = purposes
        return kwargs

    def query_memory(self, query: str) -> dict:
        """检索记忆：走完整 P 链路 + StoryRank 故事化，返回记忆故事片段

        重排与压缩都在 StoryRank 内部完成，产出的是**一段**叙事，不提供条数上限：
        早期这里有一个 `rerank_k` 做 `stories[:k]`，但 `stories` 长度恒为 1，
        参数从未生效，且"截断叙事"本身没有语义（截一半的故事不可读）。
        """
        if self.retriever is None:
            return {"error": "检索链路未初始化（需要 embedding）", "stories": []}

        # 检索前对齐：面板等外部进程对图谱的增删改需先进入向量库。
        # 持运行期锁，与图谱切换（清空+重建向量）互斥，避免读到向量中间态。
        with self._runtime_lock:
            self._refresh_before_read()
        # 目的推断（含可选帧编译）是 LLM 网络调用：放在运行期锁/图锁之外完成，
        # 避免阻塞后台维护写路径、切图与并发检索。
        kwargs = self._prefetch_purpose_kwargs(query, self._story_kwargs(query))
        with self._runtime_lock:
            try:
                # 检索必须与「图结构写入」互斥：后台维护线程（MaintenanceScheduler）
                # 在 GraphBuilder.apply_ops() 里持同一把 `_lock` 增删节点/边，而
                # networkx 的邻居遍历不是线程安全的——并发读会抛
                # `dictionary changed size during iteration` 或读到半张图。
                # 与 ALM 侧 `space._search_locked` 持同一口径（那边也是整段持锁）。
                with self._lock:
                    # 每次检索视为一次联想会话，重置同会话饱和计数（跨会话终身增强保留）
                    if self.retriever.path_tracker is not None:
                        self.retriever.path_tracker.start_session()
                    # StoryRank：检索 → 连通性粗筛 → 故事化（不生成回复，交由 Agent 处理）
                    # render_timestamps=True：把节点「记录于 <日期>」交给叙事整理，让上层 LLM
                    # 自己判断时间关系，而不依赖独立的时序锚点网络。
                    # 运行时参数统一由 _story_kwargs 提供（种子/跳数/扩展数，
                    # 以及峰值上限、种子余弦下限与可选的结构化目的帧）
                    result = self.retriever.retrieve_with_story(
                        query, with_response=False, render_timestamps=True, **kwargs,
                    )
                stories = result.get("stories", [])
                return {
                    "stories": stories,
                    # StoryRank 只回 `used` 计数，不再回采纳/丢弃的 id 列表
                    # （理由见 InferenceEngine.story_rank 的 Returns）。
                    "story_used": result.get("story_used", 0),
                    # 降级叙事与"寻峰筛掉多少"此前只在服务端可见：调用方拿到的
                    # 只是一个正常的故事串，看不出它是拼接降级产物、也看不出
                    # 峰值带宽是否退化成"几乎全收"。这三项只回观测值，不改判定。
                    "story_degraded": bool(result.get("story_degraded")),
                    "peak_band": result.get("peak_band") or {},
                    "purpose_pass": result.get("purpose_pass") or [],
                    "total_matched": result.get("total_candidates", 0),
                    "returned": len(stories),
                    "query": query,
                    "purpose": result.get("purpose"),
                    "method": "story_rank",
                }
            except Exception as e:
                logging.error(f"StoryRank 检索失败: {e}", exc_info=True)
                return {"error": str(e), "stories": [], "method": "story_rank_failed"}

    # ---- 笔记 / 知识层 ----

    def _ensure_kw_index_locked(self) -> None:
        """按需重建倒排表。调用方须持有 `self._lock`。"""
        if not self._kw_dirty:
            return
        nodes = []
        for nid, nd in self.graph.graph.nodes(data=True):
            if nd.get("deprecated") or nd.get("forgotten"):
                continue
            content = nd.get("content") or ""
            if not content.strip():
                continue
            nodes.append({
                "id": nid,
                "content": content,
                "metadata": nd.get("metadata") or {},
                "timestamp": nd.get("timestamp"),
            })
        self._kw_index.build(nodes)
        self._kw_dirty = False

    def query_knowledge(self, query: str, top_k: int = NOTE_TOP_K) -> dict:
        """关键词精确检索：对**全部**活跃节点做字面匹配（可选 rerank）。"""
        query = (query or "").strip()
        if not query:
            return {"error": "query 不能为空", "notes": []}
        try:
            top_k = max(1, min(int(top_k), NOTE_MAX_TOP_K))
        except (TypeError, ValueError):
            top_k = NOTE_TOP_K

        # 外部（面板）可能刚改过图；先重载，再建索引。
        self._refresh_graph_only()
        with self._lock:
            self._ensure_kw_index_locked()
            candidate_k = min(NOTE_MAX_TOP_K, max(top_k * 3, top_k))
            hits = self._kw_index.search(query, top_k=candidate_k)

        reranked = False
        if self.reranker is not None and hits:
            try:
                order = self.reranker.rerank(query, [h["content"] for h in hits])
            except Exception as e:
                logging.getLogger("mcp").warning("知识层 rerank 失败（沿用关键词序）: %s", e)
                order = None
            if order:
                hits = [hits[i] for i, _ in order if 0 <= i < len(hits)]
                reranked = True

        notes = []
        for hit in hits[:top_k]:
            meta = hit.get("metadata") or {}
            content = hit.get("content") or ""
            shown, truncated = truncate_for_return(content, NOTE_TEXT_LIMIT)
            item = {
                "node_id": hit["node_id"],
                "text": shown,
                "score": hit["score"],
                "truncated": truncated,
            }
            for key in ("title", "observed_at", "source_hint", "fidelity", "channel"):
                if meta.get(key) is not None:
                    item[key] = meta[key]
            if meta.get("time_inferred"):
                item["time_inferred"] = True
            notes.append(item)

        return {
            "notes": notes,
            "returned": len(notes),
            "query": query,
            "method": "keyword+rerank" if reranked else "keyword",
        }

    def run_chain_trace(self, query: str, on_stage=None) -> dict:
        """面板「调用测试」用：走同一条真实链路，但把每一段轨迹都带回来。

        与 query_memory 的差别**只在返回体**：那边是给 MCP 工具调用方的精简结果，
        这里返回完整轨迹（意图 / 每跳候选与分数 / 峰值 / storyrank 采纳），并支持
        on_stage 回调把阶段事件实时抛给面板。检索与打分逻辑完全共用，不另写一份链路。
        """
        if self.retriever is None:
            raise RuntimeError("检索链路未初始化（需要 embedding 配置）")

        def _safe(value):
            """转成可 JSON 序列化的形式：枚举取 value、numpy 标量取 item、元组转列表"""
            if isinstance(value, dict):
                return {str(k): _safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple, set)):
                return [_safe(v) for v in value]
            if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
                return value
            if isinstance(value, float):
                return round(value, 6)
            if hasattr(value, "value"):        # 枚举（如 RelationType）
                return _safe(value.value)
            if hasattr(value, "item"):         # numpy 标量
                return _safe(value.item())
            return str(value)

        # 检索前对齐 + 与图谱切换互斥（见 __init__ 的 _runtime_lock 说明）
        with self._runtime_lock:
            self._refresh_before_read()
        # 目的推断（含可选帧编译）是 LLM 网络调用：在运行期锁/图锁之外完成
        kwargs = self._prefetch_purpose_kwargs(query, self._story_kwargs(query))
        with self._runtime_lock:
            # 与 query_memory 同口径：检索期间持图锁，避免与后台维护的图写入并发
            with self._lock:
                # 每次检索视为一次联想会话，重置同会话饱和计数（跨会话终身增强保留）
                if self.retriever.path_tracker is not None:
                    self.retriever.path_tracker.start_session()
                # 运行时参数与 query_memory 保持同一来源（面板可调）
                rp = self.params.get("retrieval", {})
                seed_k = int(rp.get("seed_k", 5))
                max_hops = int(rp.get("max_hops", 5))
                expand_k = int(rp.get("expand_k", 0)) or None

                result = self.retriever.retrieve_with_story(
                    query, with_response=False, render_timestamps=True,
                    on_stage=on_stage, **kwargs,
                )
            stories = result.get("stories", [])
            # 「经过的节点」= PAR 每跳候选的并集（面板据此在图谱里做激活呈现）
            visited = []
            for hop in result.get("hop_history", []):
                for cand in hop.get("candidates", []):
                    cid = cand.get("id")
                    if cid and cid not in visited:
                        visited.append(cid)
            return _safe({
                "query": query,
                "purpose": result.get("purpose"),
                "hop_history": result.get("hop_history", []),
                "peak_memories": result.get("peak_memories", []),
                "peak_scores": result.get("peak_scores", {}),
                "visited_ids": visited,
                "stories": stories,
                "story_used": result.get("story_used", 0),
                "total_candidates": result.get("total_candidates", 0),
                "method": "story_rank",
                "params": {"seed_k": seed_k, "max_hops": max_hops, "expand_k": expand_k},
            })

    def temporal_lookup(self, query: str, k_seed: int = None, max_facts: int = None,
                        max_anchors: int = None) -> dict:
        """独立单跳时序工具（仅"时间→事件"反向）。

        走检索链路自身的 temporal_lookup：语义匹配到时间锚点 → 沿 TEMPORAL 反向取共时事件。
        不进入主检索/故事化流程，不挤占主检索候选集。
        """
        if self.retriever is None:
            return {"error": "检索链路未初始化", "time_anchor": {"id": None, "content": ""}, "facts": []}
        # 与 query_memory / run_chain_trace 同口径：
        #   `_runtime_lock` 与「切图（清空+重建向量）」互斥；
        #   `_lock` 与「后台维护的图写入」互斥（networkx 遍历不可与写入并发）。
        with self._runtime_lock:
            try:
                self._refresh_before_read()  # 同步外部进程对图谱的改动
                rp = self.params.get("retrieval", {})
                k_seed = int(rp.get("temporal_k_seed", 8)) if k_seed is None else k_seed
                max_facts = int(rp.get("temporal_max_facts", 8)) if max_facts is None else max_facts
                max_anchors = int(rp.get("temporal_max_anchors", 3)) if max_anchors is None else max_anchors
                with self._lock:
                    res = self.retriever.temporal_lookup(
                        query, k_seed=k_seed, max_facts=max_facts, max_anchors=max_anchors
                    )
            except Exception as e:
                logging.error(f"temporal_lookup 失败: {e}", exc_info=True)
                return {"error": str(e), "time_anchor": {"id": None, "content": ""}, "facts": []}
        if isinstance(res, dict) and not res.get("matches"):
            if res.get("rejected"):
                # 拒答 ≠ 检索失败：库里确实没有该时段的锚点。此处不能引导改走主检索，
                # 否则上层会反复换查询，而真实原因是"该时间没有记忆"。
                res["note"] = ("查询指定的时间在库中无对应锚点，已按拒答返回空（不是检索失败）。"
                               "若该时段确实有记忆，说明抽取未产出时间锚点，可让用户补充具体日期。")
            else:
                res["note"] = ("未定位到可用时间锚点；这可能是‘事件→时间/因果联想’类问题，"
                               "考虑改用 dba_query_memory。")
        return res

    # ---- 活动追踪（供空闲巡检）----

    def touch(self, source: str = ""):
        """记一次活动。任何工具的调用都算——空闲巡检据此判断是否需要让路。

        注意巡检工具自己也会 touch（它们在 dispatch 层统一记录），这让巡检天然
        "自我节流"：刚跑完一次巡检，空闲计时重新开始，不会连轴转。
        """
        with self._activity_lock:
            self._last_activity = time.time()

    def last_activity(self) -> float:
        with self._activity_lock:
            return self._last_activity

    def idle_seconds(self) -> float:
        return time.time() - self.last_activity()

    def is_idle(self, idle_seconds: float) -> bool:
        return self.idle_seconds() >= idle_seconds

    def review_sources(self, batch_id: str = None, max_batches: int = 3) -> dict:
        """溯源巡检：把"该批原文 + 该批产出的节点"交给 LLM 核对，**只报不改**。

        依赖原文按批次落盘（默认开启；`ARIADNE_SOURCE_STORE=0` 会关闭）。仅读取
        `sources/` 目录，不写图谱；LLM 调用在锁外进行（持锁只做一次节点快照）。

        与 review_graph 共用 `_review_running` 非阻塞互斥（该锁为 RLock：空闲巡检整轮
        持锁后再调用本方法，同线程重入必须放行）。这样两次手动调用、以及手动与自动
        巡检之间都不会并发跑 LLM。
        """
        if not self._review_running.acquire(blocking=False):
            return {"error": "已有一次巡检正在进行，请稍后再试", "running": True}
        try:
            self._refresh_graph_only()  # 体检前重载外部改动

            return self._review_sources_impl(batch_id=batch_id, max_batches=max_batches)
        finally:
            self._review_running.release()

    def _review_sources_impl(self, batch_id: str = None, max_batches: int = 3) -> dict:
        source_dir = getattr(self.dba, "source_dir", None)
        if not source_dir:
            return {
                "error": "未开启原文存储，无法做溯源核对",
                "hint": "原文存储默认开启；本次未启用说明 env 里显式设了 "
                        "ARIADNE_SOURCE_STORE=0。确认隐私与体积可接受后删掉该项并重启。",
            }
        inference = getattr(self.retriever, "inference", None)
        if inference is None:
            return {"error": "检索链路未初始化，无法调用 LLM 做核对"}

        if batch_id:
            targets = [{"batch_id": batch_id}]
        else:
            targets = list_batches(source_dir, limit=max_batches)
        if not targets:
            return {"error": "没有可用的批次原文", "source_dir": str(source_dir)}

        reports = []
        for t in targets:
            bid = t.get("batch_id")
            batch = load_batch(source_dir, bid)
            if not batch:
                continue
            nodes_text, node_ids = self._snapshot_batch_nodes(bid)
            if not nodes_text:
                reports.append({
                    "batch_id": bid,
                    "note": "该批产出的节点已不在图中（可能被合并、废弃或遗忘），跳过核对",
                })
                continue
            verdict = inference.audit_source(render_batch_text(batch), nodes_text)
            report = {
                "batch_id": bid,
                "rounds": len(batch.get("rounds") or []),
                "audited_nodes": node_ids,
            }
            if isinstance(verdict, dict) and verdict.get("error"):
                # 核对失败必须显式保留 error，不能被当成长度 0 的正常结果折叠掉
                report["error"] = verdict["error"]
            elif isinstance(verdict, dict):
                report.update(verdict)
            else:
                report["error"] = f"核对返回非对象结果（{type(verdict).__name__}）"
            reports.append(report)

        total_unsupported = sum(len(r.get("unsupported") or []) for r in reports)
        total_missing = sum(len(r.get("missing") or []) for r in reports)
        batch_errors = sum(1 for r in reports if r.get("error"))
        result = {
            "batches": reports,
            "summary": {
                "batches_checked": len(reports),
                "unsupported": total_unsupported,
                "missing": total_missing,
                "errors": batch_errors,
            },
            "note": ("本报告只做核对，**未修改图谱**。确认后请用 dba_intervene 落盘："
                     "无据节点用 deprecate（保留痕迹）或 delete_node（彻底删除），"
                     "漏抽的事实用 create_node 补上（可带 evidence 与 timestamp）。"
                     "注意：原文落盘时已做标识脱敏，个别片段可能带 ***。"),
        }
        if reports and batch_errors == len(reports):
            result["error"] = "全部批次溯源核对失败（详见 batches[].error）"
        return result

    def _snapshot_batch_nodes(self, batch_id: str):
        """持锁取一次快照：source_ref == batch_id 的节点（只读，锁外做 LLM 调用）"""
        with self._lock:
            lines, ids = [], []
            for nid, nd in self.graph.graph.nodes(data=True):
                if nd.get("source_ref") != batch_id:
                    continue
                if nd.get("deprecated") or nd.get("forgotten"):
                    continue
                nt = nd.get("node_type")
                nt_val = nt.value if hasattr(nt, "value") else str(nt)
                ev = f'  evidence: {nd["evidence"]}' if nd.get("evidence") else ""
                lines.append(f"[{nid}]（{nt_val}）{nd.get('content') or ''}{ev}")
                ids.append(nid)
        return "\n".join(lines), ids

    def review_graph(self, threshold: float = 0.85, max_pairs: int = 50,
                     include_isolated: bool = True) -> dict:
        """图谱体检（**只读**）：找语义高度相似的节点对与孤立节点，不修改图谱。

        设计取舍：
        - **只发现候选，不下判断**——是否真的同一条事实、要不要合并，交给上层结合
          上下文判断，确认后用 `dba_intervene`（update_node / delete_node）落盘。
          因此本工具不调 LLM、不写图，也就不存在与检索的写冲突。
        - 相似度计算是 O(n²)，**不能持锁跑**：只在开始时持锁取一次快照
          （节点字段 + 向量缓存浅拷贝），随后放锁做纯计算。
        """
        if not self._review_running.acquire(blocking=False):
            return {"error": "已有一次巡检正在进行，请稍后再试", "running": True}
        try:
            self._refresh_graph_only()  # 体检前重载外部改动
            with self._lock:
                active = []
                for nid, nd in self.graph.graph.nodes(data=True):
                    if nd.get("deprecated") or nd.get("forgotten"):
                        continue
                    # 笔记是无边节点，参与“重复对”会给巡检制造噪声
                    if (nd.get("metadata") or {}).get("channel") == "note":
                        continue
                    active.append({
                        "id": nid,
                        "content": nd.get("content") or "",
                        "node_type": nd.get("node_type"),
                    })
                # 在 VectorStore 自己的锁内取快照：只持图锁遍历其字典会与并发
                # reconcile / 向量写入撞车（dictionary changed size during iteration）
                if self.vector_store:
                    snap = getattr(self.vector_store, "snapshot_content_vectors", None)
                    vectors = (snap() if callable(snap)
                               else dict(self.vector_store._content_vectors))
                else:
                    vectors = {}

            pairs = find_duplicate_candidates(
                active, vectors, threshold=threshold, max_pairs=max_pairs,
            )
            index = {n["id"]: n for n in active}
            for p in pairs:
                for side in ("a", "b"):
                    nd = index.get(p[side]) or {}
                    p[side] = {
                        "id": p[side],
                        "content": truncate_for_return(
                            nd.get("content", "") or "", INSPECT_TEXT_LIMIT)[0],
                        "node_type": (str(nd.get("node_type") or "").split(".")[-1].lower()),
                    }

            isolated = []
            isolated_total = 0
            # 原文兜底节点（channel=raw）：抽取没产出时把原文落成的 THING。
            # 它们天生没有边，**不能算孤立**（否则永远被报成待处理）；但也需要
            # 主动浮出来——兜底只是"保证不丢"，不是"处理完了"，长期堆着会稀释检索。
            raw_backlog = []
            raw_total = 0
            with self._lock:
                for nid, nd in self.graph.graph.nodes(data=True):
                    if nd.get("deprecated") or nd.get("forgotten"):
                        continue
                    channel = (nd.get("metadata") or {}).get("channel")
                    if channel == "raw":
                        raw_total += 1
                        if len(raw_backlog) < REVIEW_MAX_ISOLATED:
                            raw_backlog.append({
                                "id": nid,
                                "content": truncate_for_return(
                                    nd.get("content") or "", INSPECT_TEXT_LIMIT)[0],
                                "timestamp": nd.get("timestamp"),
                            })
                        continue
                    if channel == "note" or not include_isolated:
                        continue
                    if self.graph.graph.in_degree(nid) + self.graph.graph.out_degree(nid):
                        continue
                    isolated_total += 1
                    if len(isolated) < REVIEW_MAX_ISOLATED:
                        isolated.append({
                            "id": nid,
                            "content": truncate_for_return(
                                nd.get("content") or "", INSPECT_TEXT_LIMIT)[0],
                        })

            return {
                "scanned": len(active),
                "duplicate_candidates": pairs,
                "isolated_nodes": isolated,
                "isolated_total": isolated_total,
                "raw_backlog": raw_backlog,
                "raw_total": raw_total,
                "threshold": threshold,
                "note": ("本报告只做候选发现，**未修改图谱**。确认后请用 dba_intervene "
                         "（update_node 合并内容 / delete_node 删除冗余）落盘；"
                         "注意节点类型为 thing 的短内容（如日期锚点）已默认排除在比对之外。"
                         "raw_backlog 是抽取失败时的原文兜底节点：它们不进图结构、"
                         "但会参与检索，确认后可整理成正常记忆或用 delete_node 删除。"),
            }
        finally:
            self._review_running.release()

    def inspect_graph(self, node_id: str = None) -> dict:
        """查看图谱：指定节点展开 1-hop 邻居"""
        self._refresh_graph_only()  # 让查看结果与面板编辑保持一致
        if not node_id:
            return {"error": "缺少 node_id"}
        # 持锁遍历：后台维护/图谱切换线程会增删节点边，锁外遍历可能抛
        # RuntimeError: dictionary changed size during iteration
        with self._lock:
            return self._inspect_graph_locked(node_id)

    def _inspect_graph_locked(self, node_id: str) -> dict:
        if node_id not in self.graph.graph.nodes:
            return {"error": f"节点不存在: {node_id}"}

        nid = node_id
        nodes = []
        edges = []
        seen_nodes = {nid}

        node = self.graph.graph.nodes[nid]
        nt = node.get("node_type")
        entry = {
            "id": nid,
            "content": node.get("content", ""),
            "node_type": nt.value if hasattr(nt, "value") else str(nt),
            "deprecated": node.get("deprecated", False),
            "forgotten": node.get("forgotten", False),
        }
        # 原文支撑片段（opt-in 抽取时才有）：用于核查这条节点凭什么存在
        if node.get("evidence"):
            entry["evidence"] = node["evidence"]
        nodes.append(entry)

        # 出边
        for _, tgt, edata in self.graph.graph.out_edges(nid, data=True):
            if len(edges) >= INSPECT_MAX_EDGES:
                break
            rt = edata["rel_type"]
            tgt_node = self.graph.graph.nodes[tgt]
            tgt_nt = tgt_node.get("node_type")
            if tgt not in seen_nodes and len(nodes) < INSPECT_MAX_NEIGHBORS + 1:
                seen_nodes.add(tgt)
                nodes.append(self._neighbor_entry(tgt, tgt_node, tgt_nt))
            edges.append({
                "from": nid,
                "to": tgt,
                "type": rt.value if hasattr(rt, "value") else str(rt),
            })

        # 入边
        for src, _, edata in self.graph.graph.in_edges(nid, data=True):
            if len(edges) >= INSPECT_MAX_EDGES:
                break
            rt = edata["rel_type"]
            src_node = self.graph.graph.nodes[src]
            src_nt = src_node.get("node_type")
            if src not in seen_nodes and len(nodes) < INSPECT_MAX_NEIGHBORS + 1:
                seen_nodes.add(src)
                nodes.append(self._neighbor_entry(src, src_node, src_nt))
            edges.append({
                "from": src,
                "to": nid,
                "type": rt.value if hasattr(rt, "value") else str(rt),
            })

        out = {"nodes": nodes, "edges": edges}
        # 截断必须显式告知：否则调用方会把"只有 80 个邻居"当成事实
        out["truncated"] = len(edges) >= INSPECT_MAX_EDGES or len(nodes) > INSPECT_MAX_NEIGHBORS
        return out

    @staticmethod
    def _neighbor_entry(nid: str, node: dict, nt) -> dict:
        """1-hop 邻居的精简表示：正文按 INSPECT_TEXT_LIMIT 截断"""
        content = node.get("content", "") or ""
        shown, truncated = truncate_for_return(content, INSPECT_TEXT_LIMIT)
        entry = {
            "id": nid,
            "content": shown,
            "node_type": nt.value if hasattr(nt, "value") else str(nt),
        }
        if truncated:
            entry["truncated"] = True
        return entry

    def intervene(self, action: str, params: dict) -> dict:
        """人工干预 CRUD 操作（跨进程文件锁 + 进程内锁保护）"""
        with self.write_guard():
            with self._lock:
                return self._intervene_impl(action, params)

    def _intervene_impl(self, action: str, params: dict) -> dict:
        """intervene 实际实现（在锁内调用）"""
        result = {"action": action, "success": True}
        try:
            if action == "create_node":
                nt = NODE_TYPES.get(params.get("node_type", "").upper())
                if not nt:
                    return {"error": f"无效的节点类型: {params.get('node_type')}"}
                content = params.get("content", "")
                # 空内容会建出脏节点（且会用空串做 embedding 污染向量库），在入口挡掉
                if not isinstance(content, str) or not content.strip():
                    return {"error": "content 不能为空", "action": action}
                # 与 update_node 同一口径：人工干预是绕过抽取层的旁路，
                # 不设上限等于给了另一条"把超大文本固化进图"的通道。
                if len(content) > MAX_NODE_CONTENT_LENGTH:
                    return {"error": f"content 超过 {MAX_NODE_CONTENT_LENGTH} 字符上限",
                            "action": action}
                # 精确重复：直接拒绝（零误判）
                for nid, nd in self.graph.graph.nodes(data=True):
                    if (nd.get("content") or "").strip() == content.strip():
                        return {
                            "action": action,
                            "success": False,
                            "duplicate_of": nid,
                            "existing_content": nd.get("content", ""),
                            "message": (f"内容与已有节点 {nid} 完全相同，已拒绝创建；"
                                        "如需修改请改用 update_node。"),
                        }

                # 语义疑似重复：只提示、不阻断。短内容（如「2026年9月7日」这类日期锚点）
                # 在向量空间里彼此高度相似，据余弦拒绝会挡住合法的日期锚点建设。
                hint = self._semantic_duplicate_hint(content)

                # 可选时间戳：与抽取路径一致，允许调用方给人工节点注入记录时间
                ts = params.get("timestamp")
                if ts is not None and (isinstance(ts, bool) or not isinstance(ts, int)):
                    return {"error": "timestamp 必须为 Unix 毫秒整数，或省略", "action": action}

                # 动态计算 ID，避免与 DBA 维护新建节点冲突导致静默覆盖
                self._next_node_id = self._compute_next_id()
                nid = f"n{self._next_node_id}"
                self._next_node_id += 1
                self.graph.graph.add_node(
                    nid,
                    content=content,
                    node_type=nt,
                    metadata={},
                    deprecated=False,
                    forgotten=False,
                )
                if ts is not None:
                    self.graph.graph.nodes[nid]["timestamp"] = ts
                # 同步向量库，使人工创建的节点可被 P 链路检索
                if self.vector_store is not None:
                    try:
                        self.vector_store.add_memories([nid], [content])
                    except Exception:
                        self.graph.graph.remove_node(nid)
                        raise
                result["node"] = {"id": nid, "content": content,
                                  "node_type": params.get("node_type", "").upper()}
                if ts is not None:
                    result["node"]["timestamp"] = ts
                if hint:
                    result["duplicate_warning"] = hint
                self._save()

            elif action == "update_node":
                nid = params["node_id"]
                if nid not in self.graph.graph.nodes:
                    return {"error": f"节点不存在: {nid}"}
                node = self.graph.graph.nodes[nid]
                # 先全部校验通过再落地：否则 content 已就地改 / 向量已更新，随后校验失败
                # 直接 return 会跳过 _save（mtime 未变又不会重载）→ 内存与磁盘静默不一致
                new_type = None
                if "node_type" in params:
                    new_type = NODE_TYPES.get(str(params["node_type"]).upper())
                    if not new_type:
                        return {"error": f"无效的节点类型: {params['node_type']}", "action": action}
                # 允许给存量节点补时间戳（节点的创建时间无法由抽取侧回填，只能手工注入）
                ts = params.get("timestamp")
                if "timestamp" in params and ts is not None and (
                        isinstance(ts, bool) or not isinstance(ts, int)):
                    return {"error": "timestamp 必须为 Unix 毫秒整数，或 null 表示清空",
                            "action": action}
                if "content" in params:
                    new_content = params["content"]
                    # 与 create_node 同口径：非字符串 / 空 / 超长都会写坏图（后续
                    # `content.strip()` 全线 AttributeError），必须在落地前挡掉
                    if not isinstance(new_content, str) or not new_content.strip():
                        return {"error": "content 必须是非空字符串", "action": action}
                    if len(new_content) > MAX_NODE_CONTENT_LENGTH:
                        return {"error": f"content 超过 {MAX_NODE_CONTENT_LENGTH} 字符上限",
                                "action": action}
                    old_content = node.get("content", "")
                    node["content"] = new_content
                    # 同步向量（失败时回滚内容并向调用方报错，与 GraphBuilder 一致）
                    if self.vector_store is not None:
                        try:
                            self.vector_store.update_memories([nid], [new_content])
                        except Exception as e:
                            node["content"] = old_content
                            return {"error": f"向量更新失败，内容已回滚: {e}", "action": action}
                if new_type is not None:
                    node["node_type"] = new_type
                if "deprecated" in params:
                    node["deprecated"] = bool(params["deprecated"])
                if "timestamp" in params:
                    node["timestamp"] = ts
                result["node"] = {"id": nid, "content": node.get("content", ""),
                                  "timestamp": node.get("timestamp")}
                self._save()

            elif action == "delete_node":
                nid = params["node_id"]
                if nid not in self.graph.graph.nodes:
                    return {"error": f"节点不存在: {nid}"}
                # 先清向量、再删图节点：原先"先删图、后清向量"在向量清理失败时会留下
                # 「内存图已删 / YAML 未删」的部分状态（且 return 跳过了 _save）。
                # 现在失败即原地返回，图与向量保持一致。
                if self.vector_store is not None:
                    try:
                        self.vector_store.remove_memories([nid])
                    except Exception as e:
                        return {"error": f"向量清理失败，节点未删除: {e}", "action": action}
                self.graph.graph.remove_node(nid)
                result["deleted"] = nid
                self._save()

            elif action == "create_edge":
                src, tgt = params["source"], params["target"]
                rt = REL_TYPES.get(params.get("rel_type", "").lower())
                if not rt:
                    return {"error": f"无效的边类型: {params.get('rel_type')}"}
                if src == tgt:
                    return {"error": "不能创建自环边"}
                if src not in self.graph.graph.nodes:
                    return {"error": f"源节点不存在: {src}"}
                if tgt not in self.graph.graph.nodes:
                    return {"error": f"目标节点不存在: {tgt}"}
                # 跳转轴权重校验：权重为 0 的方向不允许建边
                src_type = self.graph.get_node_type(src)
                if src_type and get_jump_weight(src_type, rt, is_reverse=False) <= 0:
                    return {"error": f"边 {src}--[{rt.value}]-->{tgt} 在该节点类型上权重为 0，不允许创建"}
                if self.graph.graph.has_edge(src, tgt):
                    return {"error": f"边已存在: {src} -> {tgt}"}
                self.graph.graph.add_edge(src, tgt, rel_type=rt)
                # 双向类型自动补反向边
                if rt in (RelationType.SCENARIO, RelationType.SOCIAL, RelationType.ATTRIBUTE):
                    if not self.graph.graph.has_edge(tgt, src):
                        self.graph.graph.add_edge(tgt, src, rel_type=rt)
                result["edge"] = {"source": src, "target": tgt, "rel_type": params["rel_type"]}
                self._save()

            elif action == "delete_edge":
                src, tgt = params["source"], params["target"]
                if not self.graph.graph.has_edge(src, tgt):
                    return {"error": f"边不存在: {src} -> {tgt}"}
                rt = self.graph.graph.edges[src, tgt].get("rel_type")
                self.graph.graph.remove_edge(src, tgt)
                # 双向类型同步删除反向边（仅同类型配对；异类型反向边是独立关系）
                if rt in (RelationType.SCENARIO, RelationType.SOCIAL, RelationType.ATTRIBUTE):
                    if self.graph.graph.has_edge(tgt, src):
                        rev_rt = self.graph.graph.edges[tgt, src].get("rel_type")
                        if rev_rt == rt:
                            self.graph.graph.remove_edge(tgt, src)
                result["deleted"] = f"{src} -> {tgt}"
                self._save()

            elif action == "set_params":
                # 调整运行时检索参数（权重矩阵 / 种子 / 目的回归）。
                # 允许两种写法：params 直接是参数补丁，或 {"patch": {...}}。
                raw = params.get("patch") if isinstance(params.get("patch"), dict) else params
                out = self.set_params(raw)
                if out.get("error"):
                    return {"error": out["error"], "action": action}
                result["applied"] = out.get("applied")
                result["params"] = out.get("params")
                result["path"] = out.get("path")
                result["note"] = ("参数已写入共享文件并即时生效；"
                                  "WebUI 面板的「参数」页看到的是同一份配置。")

            else:
                return {"error": f"未知的干预类型: {action}"}

        except Exception as e:
            return {"error": str(e), "action": action}

        return result

    def _is_safe_save_dir(self, save_dir: str) -> bool:
        """限制 checkpoint 落盘目录在图谱目录的**子目录**内。

        `save_dir` 来自工具入参（由 LLM/Agent 提供），不约束即可被提示注入诱导写入
        任意目录；这里拒绝越出图谱目录的路径（含绝对路径与 `..`）。

        注意**必须排除图谱目录本身**：`save_checkpoint()` 固定写
        `<save_dir>/memory_graph.yaml`（非原子），而活图谱默认就叫这个名字；
        允许 `save_dir="."` 等于原地重写正在使用的图谱。
        """
        base = os.path.abspath(os.path.dirname(self.yaml_path)) if self.yaml_path else None
        if not base:
            return False
        target = os.path.abspath(save_dir if os.path.isabs(save_dir)
                                 else os.path.join(base, save_dir))
        return target.startswith(base + os.sep)

    def checkpoint(self, save_dir: str = None) -> dict:
        """保存检查点（若 DBA 管线已接入则保存完整状态）

        `save_dir` 的相对路径按**图谱目录**解析。这里必须先把路径归一化再下传：
        `save_checkpoint()` 内部用 `os.makedirs(save_dir)`，相对路径会按进程 CWD
        解析——与 `_is_safe_save_dir` 的校验口径不一致（校验的是一个位置、写的是另一个）。
        """
        base = os.path.abspath(os.path.dirname(self.yaml_path)) if self.yaml_path else None
        if save_dir:
            if not self._is_safe_save_dir(save_dir):
                return {"error": f"非法的 save_dir（仅允许图谱目录的子目录，不能是图谱目录本身）: {save_dir}"}
            target = os.path.abspath(
                save_dir if os.path.isabs(save_dir) else os.path.join(base, save_dir)
            )
        elif base:
            target = os.path.join(base, "snapshots", "latest")
        else:
            target = "snapshots/latest"

        if self.dba:
            try:
                # 与后台维护 / 人工干预共用图锁：`save_checkpoint` 内部要整图序列化。
                # 先对齐外部改动（面板可能刚改过 YAML 但本进程尚未热重载），
                # 否则会把旧内存图写进检查点；再持图锁保存，调度器状态在锁外取。
                with self._runtime_lock:
                    self._refresh_before_read()
                    with self._lock:
                        self.dba.save_checkpoint(target)
                        nodes = self.graph.node_count
                        edges = self.graph.edge_count
                shard_dir = os.path.join(target, "faiss_index", "vectors")
                has_shards = os.path.isdir(shard_dir) and any(
                    name.endswith(".npz") for name in os.listdir(shard_dir)
                )
                vectors_state = "saved" if has_shards else "empty"
                # 额外保存调度器状态
                scheduler_state = None
                if self.scheduler:
                    sched_path = Path(target) / "scheduler_state.json"
                    _write_text_atomic(
                        sched_path,
                        json.dumps(self.scheduler.save_state(), ensure_ascii=False, indent=2),
                    )
                    scheduler_state = "saved"
                return {
                    "save_dir": target,
                    "nodes": nodes,
                    "edges": edges,
                    "vectors": vectors_state,
                    "builder_state": "saved",
                    "scheduler_state": scheduler_state,
                }
            except Exception as e:
                return {"error": str(e), "save_dir": target}

        # 回退：仅保存 YAML
        Path(target).mkdir(parents=True, exist_ok=True)
        out_path = Path(target) / "memory_graph.yaml"
        with self._lock:
            data = self.graph.to_dict()
            nodes = self.graph.node_count
            edges = self.graph.edge_count
        _write_text_atomic(
            out_path,
            yaml.dump(data, allow_unicode=True, default_flow_style=False, sort_keys=False),
        )
        return {
            "save_dir": str(out_path),
            "nodes": nodes,
            "edges": edges,
        }

    def get_stats(self) -> dict:
        """获取系统统计信息"""
        self._refresh_graph_only()  # 统计口径与面板编辑保持一致
        with self._lock:
            nodes = list(self.graph.graph.nodes(data=True))
            total_edges = self.graph.edge_count
            deprecated = sum(1 for _, d in nodes if d.get("deprecated"))
            forgotten = sum(1 for _, d in nodes if d.get("forgotten"))

            node_types = {}
            for _, d in nodes:
                nt = d.get("node_type")
                key = nt.value if hasattr(nt, "value") else str(nt)
                node_types[key] = node_types.get(key, 0) + 1

            notes = sum(
                1 for _, d in nodes
                if (d.get("metadata") or {}).get("channel") == "note"
            )
            # 抽取失败时的原文兜底节点：数量持续增长说明抽取在稳定失败，需要处理
            raw_fallback = sum(
                1 for _, d in nodes
                if (d.get("metadata") or {}).get("channel") == "raw"
            )

            return {
                "total_nodes": len(nodes),
                "total_edges": total_edges,
                "deprecated": deprecated,
                "forgotten": forgotten,
                "active": len(nodes) - deprecated - forgotten,
                "notes": notes,
                "raw_fallback": raw_fallback,
                "node_types": node_types,
            }


# ---- MCP Tool Schema ----

TOOL_SCHEMAS = [
    {
        "name": "dba_add_conversation",
        "description": (
            "当用户在对话中透露**长期有效**的个人信息、稳定属性、偏好/习惯、持久关系、"
            "持续中的计划/目标，或有长期影响的重大经历时，自动调用此工具记录，无需用户明确要求。"
            "判断标准是「几周或几个月后是否仍然成立、仍然有参考价值」，不是「这句话里有没有新信息」。\n"
            "不要调用：纯寒暄/客套/追问细节；一次性的日常琐事（吃了什么、临时去哪、随手买了什么）、"
            "瞬时情绪或身体感受、纯过程性描述——这类内容没有长期价值，记下来会在之后的查询里被错误召回。\n"
            "存储保证：传入的对话文本会被持久化；抽取器会再判断一次重要性，"
            "没有长期价值的内容不会写成记忆节点。\n"
            "格式要求（必须遵守）：\n"
            "1. conversation 只放说话人的原话，每行一条，格式为「[昵称] 原话」。\n"
            "2. 禁止在正文里追加旁白、解释、时间说明或总结，例如「——对上述内容作出回应」"
            "「（记录了这条信息）」都不得出现在 conversation 中；这些元信息会污染抽取结果。\n"
            "3. 每行标注说话人：`[昵称]（QQ 号码）原话`。昵称写方括号，QQ 号写紧跟其后的圆括号；"
            "系统按这个位置解析说话人。没有 QQ 号时只写 `[昵称] 原话` 即可。\n"
            "示例：conversation=\"[Shark]（QQ 1405921723）记忆库现在是空的\\n[零]（QQ 3512593260）666\"。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "conversation": {
                    "type": "string",
                    "maxLength": MAX_CONVERSATION_LENGTH,
                    "description": (
                        "要记录的对话原话，每行一条「[昵称]（QQ 号码）原话」。"
                        "只包含实际说出的内容，不要追加旁白、解释、时间说明或总结。"
                        "QQ 号写在昵称后的圆括号里，便于解析说话人；"
                        "单人对话可省略昵称与 QQ。"
                    ),
                },
            },
            "required": ["conversation"],
        },
    },
    {
        "name": "dba_query_memory",
        "description": (
            "在回答用户问题、给出建议或延续话题之前，先调用此工具检索与查询相关的"
            "历史记忆，返回按因果链路整理好的一段故事。\n"
            "故事里若出现「记录于 YYYY-MM-DD」，那是这条记忆**被记下**的时间，"
            "**不是事件发生时间**，不要据此断言事情发生在哪一天。\n"
            "适用范围（除了下面 dba_temporal_lookup 明确的【在某个时间发生了什么】之外，都用这个）：\n"
            "- 问原因/为什么（因果）、现状、整体看法、与谁/什么有关、偏爱、特性\n"
            "- 问某个具体事件发生在什么时候（事件→时间）、跨多个时期的完整经历（从高中到工作…）\n"
            "- 需要跨节点联想/推理/先后顺序的记忆检索\n"
            "返回的是一段完整叙事（重排与压缩由故事整理完成），不做条数截断。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "查询文本，用于联想检索相关的记忆",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "dba_query_knowledge",
        "description": (
            "用关键词对**全部记忆节点**做字面精筛（不经过向量/联想）。\n"
            "适合找确切词：人名、地点、物品、时间表述、原文里出现过的短语；"
            "与 dba_query_memory 互补——那个负责语义联想，这个负责字面命中。"
            "返回只含节点正文，不含关系边；是否采纳由你判断。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "查询词，尽量用原文里会出现的确切词（人名、地点、物品、短语）"},
                "top_k": {
                    "type": "integer",
                    "description": f"返回条数（默认 {NOTE_TOP_K}，上限 {NOTE_MAX_TOP_K}）",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "dba_temporal_lookup",
        "description": (
            "【只在用户问“在某个具体时间点发生了哪些事/那个时间做了什么”时调用】——即“时间→事件”的共时查询。\n"
            "典型信号：昨天/今天/上周/上个月/高中学期/大二上/高三下学期 等时间词 + 做了什么/发生了什么事/经历了什么。\n"
            "它会定位到时间锚点，返回同一时间发生的几个事实节点（单跳，扁平列表），用于回答“那个时间我都干了啥”。\n"
            "注意：查询可能命中多个时间锚点（如“三年”可指大专三年或工作三年），工具会**返回全部候选锚点的事实组**，"
            "请你结合问题判断最相关的一个/多个。\n"
            "返回值里的 match_type 标明本次命中的强度，请据此决定要不要采信：\n"
            "- exact：查询里的显式日期（如“上周三”“9月7日”）字面命中了锚点，可放心使用；\n"
            "- fuzzy：查询用的是模糊时间词（前几天/最近/那天/后来），锚点来自该类词允许的时间范围，"
            "可用但精度较低，回答时不要把它说成精确日期；\n"
            "- fallback：查询不含任何时间词，返回的只是**语义最近**的锚点，**不代表时间吻合**——"
            "回答时不要断言具体日期，必要时向用户确认；\n"
            "- rejected：库里没有该时间段的记忆，已主动拒答（不是检索失败），此时 matches 为空。\n"
            "rejected 为 true 时会附 reason 说明判定依据。**此时应直接告诉用户“没有那个时段的记录”，"
            "不要拿其他时段的事实顶替，也不要反复换查询**；\n"
            "matches 为空但未拒答时另附 note，提示是否该改用 dba_query_memory。\n"
            "每条事实另带 time_consistent：false 表示该事实自带的时期词与锚点时间不相交，"
            "很可能是连边错配（时间上对不上），请勿据此断言；null 表示事实里没有时期词、无法判定。\n"
            "【不要用于】以下场景——这些请改用 dba_query_memory：\n"
            "- 问“什么时候做了某件事”（事件→时间，如‘什么时候开始学吉他’）\n"
            "- 问“为什么/现状/整体经历/跨多个时期的完整历程”（需因果联想/多期跨越）\n"
            "- 没有明确单一时间锚点的联想类问题"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "查询文本，用于定位时间锚点并取该时间发生的共时事实",
                },
                "k_seed": {
                    "type": "integer",
                    "description": "用于语义定位时间锚点的候选数（默认 8）",
                },
                "max_facts": {
                    "type": "integer",
                    "description": "每个锚点最多返回的共时事实数（默认 8，0 表示不截断）",
                },
                "max_anchors": {
                    "type": "integer",
                    "description": "最多返回的时间锚点候选数（默认 3，按相关性从高到低）",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "dba_inspect_graph",
        "description": "查看图谱：指定节点展开 1-hop 邻居",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node_id": {
                    "type": "string",
                    "description": "节点 ID（如 n12），展开其 1-hop 邻居",
                },
            },
            "required": ["node_id"],
        },
    },
    {
        "name": "dba_intervene",
        "description": "人工干预：创建/更新/删除节点或边，或调整运行时检索参数（权重矩阵/种子/目的回归）",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create_node", "update_node", "delete_node", "create_edge", "delete_edge",
                             "set_params"],
                    "description": "干预操作类型",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "操作参数。"
                        "create_node: {node_type, content, timestamp?}；"
                        "update_node: {node_id, content?, node_type?, deprecated?, timestamp?}"
                        "（timestamp 为 Unix 毫秒整数，null 表示清空；给存量节点补记录时间用它）；"
                        "delete_node: {node_id}；"
                        "create_edge: {source, target, rel_type}；"
                        "delete_edge: {source, target}；"
                        "set_params: {retrieval?: {seed_k, max_hops, expand_k, max_peak_nodes,"
                        " seed_cos_min, temporal_*},"
                        " scoring?: {distance_decay, jump_weight_coef, purpose_weight_coef,"
                        " purpose_filter_threshold, purpose_filter_decay,"
                        " peak_tolerance, peak_tolerance_ratio},"
                        " weights?: {节点类型: {关系类型: [正向, 反向]}}}"
                        "（只传要改的部分即可，未传字段保持现值；权重与系数取值区间 0~1）。"
                        "返回值提示：create_node 命中**完全相同**的内容时 success=false 并给出 duplicate_of；"
                        "仅是语义高度相似时创建仍成功，但附 duplicate_warning"
                        "（此时请判断是否应当改用 update_node，以免造出重复节点）。"
                    ),
                },
            },
            "required": ["action", "params"],
        },
    },
    {
        "name": "dba_checkpoint",
        "description": "保存当前图谱到检查点文件",
        "inputSchema": {
            "type": "object",
            "properties": {
                "save_dir": {
                    "type": "string",
                    "description": (
                        "保存目录（相对路径按 yaml 所在目录解析）；省略时写到 "
                        "<yaml 目录>/snapshots/latest。不能指向 yaml 目录本身"
                        "（会覆盖正在使用的图谱）"
                    ),
                },
            },
        },
    },
    {
        "name": "dba_get_stats",
        "description": "获取当前图谱的统计信息（节点数、边数、废弃节点数、raw 兜底节点数等）",
        "inputSchema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "dba_review_graph",
        "description": (
            "【图谱体检 · 只读】找出语义高度相似的节点对（疑似重复）与孤立节点，"
            "返回报告但**不修改图谱**。适合在记忆攒了一段时间后人工触发一次。\n"
            "- 不调用 LLM、不写图，因此不会与正在进行的检索/维护冲突。\n"
            "- 语义去重只对「事实陈述」有意义：类型为 thing 的短内容（日期锚点这类）"
            "默认排除——否则「2026年9月7日」与「2026年8月31日」会大量误报。\n"
            "- 孤立节点会因连续多轮无人访问而被遗忘，报告里提前暴露，可按需连边或删除。\n"
            "- raw_backlog：抽取失败时落下的**原文兜底节点**（channel=raw）。它们不进图结构、"
            "但会参与检索；兜底只保证「不丢」，不代表「处理完」，因此单独列出来提醒处理"
            "（整理成正常记忆，或用 delete_node 删除）。\n"
            "- 确认某对确实是同一条事实后，用 dba_intervene 落盘："
            "update_node 把内容合并到保留的那条，delete_node 删掉冗余的那条。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "threshold": {
                    "type": "number",
                    "description": "余弦相似度阈值，默认 0.85；调低会报出更多弱候选",
                },
                "max_pairs": {
                    "type": "integer",
                    "description": "最多返回多少对候选（默认 50，0 表示不截断）",
                },
                "include_isolated": {
                    "type": "boolean",
                    "description": "是否同时返回孤立节点列表（默认 true）",
                },
            },
        },
    },
    {
        "name": "dba_review_sources",
        "description": (
            "【溯源巡检 · 只读】用**原始对话**核对从它抽出来的节点，报三类问题且不修改图谱：\n"
            "- unsupported：节点的内容在原文里找不到支撑（把推测写成了事实这类）；\n"
            "- missing：原文里有、但没抽出来的关键事实，重点是「为什么做某个选择」"
            "（被放弃的选项、取舍依据）；\n"
            "- granularity：粒度不对（相对时间表述被独立成节点、多件事被合并成一条）。\n"
            "**只核对节点**：边不参与原文核对——边没有独立的原文依据（它由两端节点推导），"
            "连错或多余应通过 delete_edge + create_edge 重新连边来修正，而不是对着原文判真假。\n"
            "原文存储默认开启（`ARIADNE_SOURCE_STORE=0` 会关闭）；"
            "关闭时本工具返回提示。不传 batch_id 则核对最近几批。\n"
            "报告只是建议：确认后用 dba_intervene 落盘（无据节点 deprecate/delete_node，"
            "漏抽的用 create_node 补）。原文落盘时已做标识脱敏，个别片段可能带 ***。"
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "batch_id": {
                    "type": "string",
                    "description": "指定要核对哪一批（形如 b20260911-143000-ab12）；不传则取最近几批",
                },
                "max_batches": {
                    "type": "integer",
                    "description": "不指定 batch_id 时，最多核对最近多少批（默认 3）",
                },
            },
        },
    },
]


def _build_tool_list() -> list:
    """将 TOOL_SCHEMAS 转为 MCP Tool 对象列表"""
    tools = []
    for ts in TOOL_SCHEMAS:
        tools.append(Tool(
            name=ts["name"],
            description=ts["description"],
            input_schema=ts["inputSchema"],
        ))
    return tools


# 请求携带原始对话/查询正文的工具：这些内容不应落到共享操作日志（隐私），
# 与 source_store「原文落盘需 opt-in」的姿态保持一致
_OPLOG_REDACT_TOOLS = {
    "dba_add_conversation", "dba_query_memory", "dba_temporal_lookup",
    "dba_query_knowledge",
}


def _oplog_request(name: str, arguments: dict) -> dict:
    """构造写入操作日志的请求字段：敏感工具的字符串值只记长度。"""
    if name not in _OPLOG_REDACT_TOOLS or not isinstance(arguments, dict):
        return arguments
    out = {}
    for k, v in arguments.items():
        if isinstance(v, str):
            out[k] = f"<{len(v)} 字符>"
        elif isinstance(v, list):
            out[k] = [f"<{len(str(x))} 字符>" if isinstance(x, str) else x for x in v]
        else:
            out[k] = v
    return out


# 这些工具的返回值里含正文载荷：操作日志只记长度/条数（对话、笔记、检索片段
# 都不该落进共享日志）
_OPLOG_RESULT_PAYLOAD_KEYS = {
    "stories", "notes", "results", "facts", "nodes", "snippets",
    "query", "content", "text", "title", "summary", "source_hint",
}

# 其余字段中超过该长度的字符串同样按长度记，防止新增字段绕过上面的清单
_OPLOG_MAX_STRING = 200


def _oplog_result(name: str, result):
    """构造写入操作日志的返回值字段：敏感工具的正文载荷只记长度/条数。"""
    if name not in _OPLOG_REDACT_TOOLS or not isinstance(result, dict):
        return result
    out = {}
    for k, v in result.items():
        if k in _OPLOG_RESULT_PAYLOAD_KEYS:
            if isinstance(v, (list, tuple)):
                out[k] = f"<{len(v)} 条>"
            elif isinstance(v, str):
                out[k] = f"<{len(v)} 字符>"
            else:
                out[k] = v
        elif isinstance(v, str) and len(v) > _OPLOG_MAX_STRING:
            out[k] = f"<{len(v)} 字符>"
        else:
            out[k] = v
    return out


def create_mcp_server(dba: DBAServer) -> "Server":
    """构建 MCP Server 实例 (MCP v2.0 API)"""
    # 工具 handler 是协程，而下面的记忆链路全是**阻塞式**的（embedding + 多次 LLM，
    # 单次可达分钟级）。直接调用会堵住整个事件循环：SSE 下所有连接的心跳、tools/call
    # 都会被这一条请求卡住。故统一丢到线程池执行（与 ALM 侧 run_in_threadpool 同口径）。
    from starlette.concurrency import run_in_threadpool

    server = Server("ariadne")
    # 操作日志路径（与 MCP 图谱 YAML 同目录，便于追溯）
    log_path = oplog.default_oplog_path(dba.yaml_path)

    async def handle_list_tools(ctx, params: PaginatedRequestParams):
        return ListToolsResult(tools=_build_tool_list())

    async def handle_call_tool(ctx, params: CallToolRequestParams):
        name = params.name
        arguments = params.arguments or {}
        # 统一记一次活动：空闲巡检据此判断"现在有人用"，从而不启动或中途让路。
        # 放在 dispatch 层而不是各 handler 里，是为了不漏——新增工具自动被覆盖。
        dba.touch(source=name)
        # 记录本次 LLM 操作（source=llm）
        session_id = getattr(ctx, "session_id", "") if ctx is not None else ""
        actor = {
            "type": "llm",
            "model": os.environ.get("OPENAI_MODEL", ""),
        }
        if session_id:
            actor["session_id"] = session_id

        try:
            if name == "dba_add_conversation":
                result = await run_in_threadpool(dba.add_conversation, **arguments)
            elif name == "dba_query_memory":
                result = await run_in_threadpool(dba.query_memory, **arguments)
            elif name == "dba_query_knowledge":
                result = await run_in_threadpool(dba.query_knowledge, **arguments)
            elif name == "dba_temporal_lookup":
                result = await run_in_threadpool(dba.temporal_lookup, **arguments)
            elif name == "dba_inspect_graph":
                result = await run_in_threadpool(dba.inspect_graph, **arguments)
            elif name == "dba_intervene":
                result = await run_in_threadpool(dba.intervene, **arguments)
            elif name == "dba_checkpoint":
                result = await run_in_threadpool(dba.checkpoint, **arguments)
            elif name == "dba_get_stats":
                result = await run_in_threadpool(dba.get_stats)
            elif name == "dba_review_graph":
                result = await run_in_threadpool(dba.review_graph, **arguments)
            elif name == "dba_review_sources":
                result = await run_in_threadpool(dba.review_sources, **arguments)
            else:
                return CallToolResult(
                    content=[TextContent(
                        type="text",
                        text=json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False),
                    )],
                    isError=True,
                )
        except Exception as e:
            # 参数不匹配单独上报：工具分发用 `**arguments` 直调，参数名拼错 / 多传
            # 未知字段抛的是 TypeError；若与真正的服务端故障混在一起，调用方会误判
            # 成「服务挂了」。只按消息特征识别，其它 TypeError 仍按内部错误处理。
            text = str(e)
            if isinstance(e, TypeError) and (
                "unexpected keyword argument" in text
                or "required positional argument" in text
                or ("missing" in text and "argument" in text)
            ):
                oplog.log_operation("llm", op=name, request=_oplog_request(name, arguments),
                                    result=_oplog_result(name, {"status": "bad_arguments",
                                                                "error": text}),
                                    actor=actor, tool=name, path=log_path)
                return CallToolResult(
                    content=[TextContent(
                        type="text",
                        text=json.dumps({"error": f"参数不匹配: {text}"},
                                        ensure_ascii=False, indent=2),
                    )],
                    isError=True,
                )
            # 与 ALM 侧同口径：原始异常可能带文件路径、上游响应片段甚至记忆正文，
            # 只回一个可对账的 error_id，明细留在服务端日志。
            error_id = uuid.uuid4().hex[:8]
            logging.getLogger("mcp").exception(
                "工具调用失败 tool=%s error_id=%s", name, error_id
            )
            oplog.log_operation("llm", op=name, request=_oplog_request(name, arguments),
                                result=_oplog_result(name, {"status": "error", "error_id": error_id}),
                                actor=actor, tool=name, path=log_path)
            return CallToolResult(
                content=[TextContent(
                    type="text",
                    text=json.dumps({"error": f"内部错误（error_id={error_id}）"},
                                    ensure_ascii=False, indent=2),
                )],
                isError=True,
            )

        oplog.log_operation("llm", op=name, request=_oplog_request(name, arguments),
                            result=_oplog_result(name, result),
                            actor=actor, tool=name, path=log_path)
        # 业务失败（工具自身返回 {"error": ...}）必须带 isError=true：
        # 否则调用方只能从正文里"猜"这次是失败还是成功但为空。
        failed = isinstance(result, dict) and bool(result.get("error"))
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(result, ensure_ascii=False, indent=2))],
            isError=failed,
        )

    server.add_request_handler("tools/list", PaginatedRequestParams, handle_list_tools)
    server.add_request_handler("tools/call", CallToolRequestParams, handle_call_tool)

    return server


async def run_stdio(server: "Server"):
    """启动 stdio 模式的 MCP Server"""
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


async def run_sse(server: "Server", host: str, port: int, store: "webauth.AuthStore"):
    """启动 SSE 模式的 MCP Server

    与面板共用同一份凭据文件（``<图谱目录>/auth.json``），客户端用 HTTP Basic；
    也可用 ``ARIADNE_MCP_TOKEN`` 走 Bearer。凭据文件里仍是初始密码时拒绝
    Basic，避免默认账号被长期使用（先在 WebUI 面板改密再接入）。
    """
    import uvicorn
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.responses import Response
    from starlette.routing import Mount, Route

    sse = SseServerTransport("/messages/")

    async def handle_sse(request):
        async with sse.connect_sse(
            request.scope, request.receive, request._send
        ) as streams:
            await server.run(
                streams[0], streams[1],
                server.create_initialization_options(),
            )
        # 返回空响应，避免 Starlette 因 endpoint 返回 None 报 "NoneType is not callable"
        return Response()

    starlette_app = Starlette(
        routes=[
            Route("/sse", endpoint=handle_sse),
            Mount("/messages/", app=sse.handle_post_message),
        ],
    )
    # MCP 没有登录页：未通过一律 401
    starlette_app.add_middleware(
        webauth.AuthMiddleware,
        store=store,
        bearer_token=webauth.load_bearer_token(),
        exempt_paths=(),
        login_path=None,
    )

    # limit_concurrency：SSE 连接是长连接（每个客户端至少一条），不设上限等于
    # 任何一个能连上端口的进程都能把文件描述符/内存耗尽。256 对正常使用远远够用。
    # timeout_graceful_shutdown：SSE 连接不会自己结束，默认（None）会一直等下去，
    # 最终被 docker stop 的 10s 超时 SIGKILL，导致 finally 里的调度器 flush 来不及执行。
    # 给 8s 上限，配合 compose 的 stop_grace_period=20s，保证缓冲里的对话能落库。
    config = uvicorn.Config(starlette_app, host=host, port=port, log_level="info",
                            limit_concurrency=256, timeout_graceful_shutdown=8)
    http_server = uvicorn.Server(config)
    await http_server.serve()


class GraphSwitchWatcher(threading.Thread):
    """轮询共享指针文件，把面板登记的「切到某图谱」请求应用到本进程。

    MCP 的 SSE 服务没有控制端点、也没有会话签名器，面板无法直接调用它，因此
    走文件契约 + 进程内自切换——与图谱 YAML / retrieval_params.yaml 的热重载
    是同一思路。指针文件与图谱同目录，切换后路径锚点不变，故构造时的
    ``yaml_path`` 可以一直复用。
    """

    def __init__(self, dba: "DBAServer", yaml_path: str, interval: float = 3.0):
        super().__init__(daemon=True, name="graph-switch-watcher")
        self.dba = dba
        self.yaml_path = yaml_path
        self.interval = max(1.0, interval)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        log = logging.getLogger("mcp")
        while not self._stop.wait(self.interval):
            try:
                request = graphlib.pending_request(self.yaml_path)
            except Exception as e:
                log.warning("读取图谱切换请求失败（忽略本次）: %s", e)
                continue
            if request:
                self._apply(request)

    def _apply(self, request: dict) -> None:
        log = logging.getLogger("mcp")
        name = str(request.get("active") or "")
        generation = request.get("generation")
        log.info("收到图谱切换请求: %s (generation=%s，来自 %s)",
                 name, generation, request.get("requested_by") or "面板")
        try:
            result = self.dba.switch_graph(graphlib.graph_path(self.yaml_path, name))
        except Exception as e:
            log.error("图谱切换失败: %s", e)
            graphlib.report_applied(self.yaml_path, generation,
                                    status="error", detail=str(e))
            return

        graphlib.report_applied(
            self.yaml_path, generation, status="ok",
            graph={"nodes": result.get("nodes"), "edges": result.get("edges")},
            vector=result.get("vector") or {},
        )
        log.info("图谱已切换为 %s（%s 节点 / %s 边，耗时 %ss）",
                 name, result.get("nodes"), result.get("edges"), result.get("seconds"))


def _env_flag(name: str) -> bool:
    """将环境变量解析为布尔值（用于 store_true 的默认值）"""
    value = os.environ.get(name)
    return value is not None and value.strip().lower() in ("1", "true", "yes", "on")


def _env_bool(name: str, default: bool) -> bool:
    """带默认值的布尔环境变量：缺失或空串时返回 default，而不是 False。"""
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    """整数环境变量；缺失或非法时告警并退回默认值。"""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logging.getLogger("mcp").warning("%s=%r 不是整数，改用默认值 %s", name, raw, default)
        return default


def _env_float(name: str, default: float) -> float:
    """浮点环境变量；缺失或非法时告警并退回默认值。"""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logging.getLogger("mcp").warning("%s=%r 不是数值，改用默认值 %s", name, raw, default)
        return default


def _local_embeddings_available() -> bool:
    """检测 sentence-transformers 是否已安装（EMBEDDING_LOCAL=true 时需要）"""
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def _print_status(graph, dba, retriever, vector_ready, args) -> None:
    """输出统一的状态日志"""
    retrieval = "P 链路（跳转轴+目的回归+寻峰）" if retriever else "未启用"
    llm = args.llm_model or "未配置"
    if args.embedding_model:
        emb = f"{args.embedding_model}（{'本地' if args.embedding_local else 'API'}）"
    else:
        emb = "未配置"
    transport = "SSE" if args.sse else "stdio"

    print("=" * 60, file=sys.stderr)
    print("[DBA MCP] 运行状态", file=sys.stderr)
    print("=" * 60, file=sys.stderr)
    print(f"  检索模式   : {retrieval}", file=sys.stderr)
    print(f"  LLM        : {llm}", file=sys.stderr)
    print(f"  Embedding  : {emb}", file=sys.stderr)
    print(f"  向量索引   : {'已就绪' if vector_ready else '未启用'}", file=sys.stderr)
    print(f"  传输模式   : {transport}", file=sys.stderr)
    print(f"  图谱规模   : {graph.node_count} 节点 / {graph.edge_count} 边", file=sys.stderr)
    print("  工具        : dba_add_conversation / dba_query_memory / "
          "dba_query_knowledge / dba_temporal_lookup / "
          "dba_inspect_graph / dba_intervene / dba_review_graph / dba_review_sources / "
          "dba_checkpoint / dba_get_stats", file=sys.stderr)
    print("=" * 60, file=sys.stderr)


def main():
    if not HAS_MCP:
        print("错误: MCP SDK 未安装。请先运行: pip install mcp", file=sys.stderr)
        sys.exit(1)

    envfile.load_dotenv()

    parser = argparse.ArgumentParser(description="DBA MCP Server")
    parser.add_argument("--yaml", default=None,
                        help="初始图谱路径（可选；仅在共享指针没有记录时作为启动提示）")
    parser.add_argument("--graph-dir", default=None,
                        help="图谱库目录（可选；默认取 --yaml 所在目录，都没有则用 ./data）")
    parser.add_argument("--params", default=None,
                        help="运行时检索参数文件（权重矩阵/种子/目的回归）；"
                             "默认与图谱同目录 retrieval_params.yaml")
    parser.add_argument("--sse", action="store_true", help="使用 SSE 网络模式（默认 stdio）")
    parser.add_argument("--host", default="127.0.0.1", help="SSE 绑定地址")
    parser.add_argument("--port", type=int, default=8766, help="SSE 端口（默认 8766，避开面板的 8765）")

    # ---- 可选 DBA 管线参数（优先级：命令行 > 环境变量）----
    parser.add_argument("--llm-model", default=os.environ.get("OPENAI_MODEL"),
                        help="LLM 模型名（默认读环境变量 OPENAI_MODEL）")
    parser.add_argument("--llm-api-key", default=os.environ.get("OPENAI_API_KEY"),
                        help="LLM API Key（默认读环境变量 OPENAI_API_KEY）")
    parser.add_argument("--llm-base-url", default=os.environ.get("OPENAI_API_BASE"),
                        help="LLM API Base URL（默认读环境变量 OPENAI_API_BASE）")
    parser.add_argument("--llm-thinking", action="store_true", default=_env_flag("OPENAI_THINKING"),
                        help="开启 LLM 思考模式（默认关闭；环境变量 OPENAI_THINKING）")
    parser.add_argument("--embedding-model", default=os.environ.get("EMBEDDING_MODEL"),
                        help="Embedding 模型名（默认读环境变量 EMBEDDING_MODEL）")
    parser.add_argument("--embedding-api-key", default=os.environ.get("EMBEDDING_API_KEY"),
                        help="Embedding API Key（默认读环境变量 EMBEDDING_API_KEY）")
    parser.add_argument("--embedding-base-url", default=os.environ.get("EMBEDDING_API_BASE"),
                        help="Embedding API Base URL（默认读环境变量 EMBEDDING_API_BASE）")
    parser.add_argument("--embedding-local", action="store_true",
                        default=_env_flag("EMBEDDING_LOCAL"),
                        help="使用本地 sentence-transformers 模型（默认读环境变量 EMBEDDING_LOCAL）")
    parser.add_argument("--vector-index", default=None, help="FAISS 索引文件路径（可选，用于恢复向量索引）")
    parser.add_argument("--restore-dir", default=None, help="从 checkpoint 目录完整恢复（图谱+向量+构建器+调度器状态）")
    parser.add_argument("--log-level", default=os.environ.get("ARIADNE_LOG_LEVEL", "INFO"),
                        help="服务日志级别（写入共享日志文件，供 WebUI 面板聚合展示；默认 INFO）")
    args = parser.parse_args()

    # 图谱目录与「用哪份图谱」都允许不指定：
    # 目录取自 --graph-dir / ARIADNE_GRAPHS_DIR → --yaml 所在目录 → ./data；
    # 用哪份则优先读共享指针（面板/MCP 上次的选择），启动参数只当首次的提示。
    _explicit_dir = args.graph_dir or os.environ.get("ARIADNE_GRAPHS_DIR")
    if _explicit_dir:
        _graph_dir = os.path.abspath(_explicit_dir)
    elif args.yaml:
        _graph_dir = graphlib.graph_dir(os.path.abspath(args.yaml))
    else:
        _graph_dir = os.path.abspath("data")
    args.yaml, _src = graphlib.resolve_startup(_graph_dir, graphlib.MCP_FIELD, args.yaml)
    args.yaml = graphlib.ensure_placeholder(args.yaml)
    print(f"[DBA MCP] 图谱目录: {_graph_dir}；启动图谱: {os.path.basename(args.yaml)}（{_src}）",
          file=sys.stderr)

    # 跨进程服务日志：写入共享 JSONL 文件（默认 <图谱目录>/ariadne.log），
    # WebUI 面板 tail 该文件即可看到 MCP 的运行日志；控制台仍只保留 WARNING 以上。
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _log_file = logbus.default_log_file_path(args.yaml)
    logbus.install_service_logging("mcp", _log_file, level=getattr(logging, args.log_level.upper(), logging.INFO))
    logging.getLogger("mcp").info("MCP 服务启动: yaml=%s log=%s", args.yaml, _log_file)

    print(f"[DBA MCP] 加载图数据: {args.yaml}", file=sys.stderr)
    graph = load_graph(args.yaml)

    # 共享锁：串行化 graph 修改（DBA 维护 + 人工干预）
    graph_lock = threading.RLock()

    # 构建 DBA 管线
    dba_instance = None
    scheduler_instance = None
    retriever_instance = None
    vector_store = None
    vector_ready = False

    # 只保留完整 DBA 链路：缺少 LLM / DBA 依赖 / 本地 embedding 依赖时直接退出
    if not args.llm_model:
        print("错误: 需要配置 LLM（--llm-model 或环境变量 OPENAI_MODEL）", file=sys.stderr)
        sys.exit(1)
    if not HAS_DBA:
        print("错误: DBA 管线依赖未安装（langchain 等），无法启动", file=sys.stderr)
        sys.exit(1)
    if args.embedding_model and args.embedding_local and not _local_embeddings_available():
        print("错误: EMBEDDING_LOCAL=true 但未安装 sentence-transformers。", file=sys.stderr)
        print("请安装本地依赖后再启动: pip install -e \".[local]\"", file=sys.stderr)
        sys.exit(1)

    if args.llm_model and HAS_DBA:
        print("[DBA MCP] 构建 DBA 管线...", file=sys.stderr)
        try:
            from dba_pipeline.extraction.maintenance_scheduler import MaintenanceScheduler, ScheduleConfig

            # Embeddings: API 或本地
            if args.embedding_model:
                if args.embedding_local:
                    embeddings = LocalEmbeddings(model_name=args.embedding_model)
                else:
                    embeddings = OpenAIEmbeddings(
                        api_key=args.embedding_api_key or args.llm_api_key or "",
                        api_base=args.embedding_base_url or args.llm_base_url or "",
                        model=args.embedding_model,
                    )
            else:
                embeddings = None

            # VectorStore
            vector_store = VectorStore(
                embeddings=embeddings,
                backend="faiss",
                persist_dir=None,
            )
            if args.vector_index:
                if os.path.exists(args.vector_index):
                    vector_store.load(args.vector_index, embeddings=embeddings)

            # GraphBuilder：与论文附录 D 的**生产**配置对齐（去重 0.92、孤立遗忘关闭）。
            # 构造函数默认 0.85 / 3 是论文里的「原型」值，直接沿用会让 MCP 比论文更
            # 激进地去重、更快遗忘孤立节点，自动图统计也就不可比。
            builder = GraphBuilder(
                graph=graph, vector_store=vector_store, lock=graph_lock,
                dedup_threshold=0.92, orphan_threshold=10 ** 9,
            )

            # LLM：远程 API 必须显式配置 key；本地模型（自定义 base_url）才用占位符
            if not args.llm_api_key and not args.llm_base_url:
                print("错误: 需要配置 LLM API Key（--llm-api-key 或环境变量 OPENAI_API_KEY）"
                      "或指定 --llm-base-url（本地模型）", file=sys.stderr)
                sys.exit(1)
            # 思考模式默认关闭。该参数只有
            # deepseek 系端点认，其它模型带上会 400，故统一由 provider.thinking_kwargs 判定。
            llm_extra = thinking_kwargs(args.llm_model, args.llm_base_url, args.llm_thinking)
            llm = ChatOpenAI(
                model=args.llm_model,
                api_key=args.llm_api_key or "not-needed",
                base_url=args.llm_base_url,
                temperature=0,
                **llm_extra,
            )

            # DBA
            dba_instance = MemoryDBA(
                llm=llm,
                graph=graph,
                vector_store=vector_store,
                graph_builder=builder,
                # 「决策与取舍」补充规则（把"被放弃的选项 / 选择依据"也抽成 REASON 节点）。
                # 仅 MCP 侧开启；ALM 侧保持关闭，避免影响 ALM 的运行行为。
                enable_choice_extraction=True,
                # 每条节点附带 evidence（原文支撑片段），供核查与后续溯源巡检使用；
                # 不进检索/叙事，仅在 inspect_graph 可见，且受子串校验兜底。
                enable_evidence=True,
                # 原文按批次落盘（溯源巡检的前提）。**默认开启**（置 0 关闭）：
                # 没有原文，`dba_review_sources` 无法核对节点是不是幻觉。落盘时做
                # 标识脱敏 + 30 天 TTL，故默认开启不改变抽取输入。
                enable_source_store=source_store_enabled(),
                source_dir=default_source_dir(args.yaml) if source_store_enabled() else None,
                # 维护判断前置开关：**默认关闭**。MCP 的写入由 agent 主动发起，
                # 它在调工具前已经判断过一次「这条值不值得记」；再 triage 一次既是
                # 重复判断，判 SKIP 后还要走 store_raw 建 raw 节点（多一次 embedding，
                # 且低信息量节点会进入检索候选）。ALM 侧相反：写入来自聊天流、
                # 不由 agent 判断，那里才是 triage 的主场。需要时置 1 打开。
                triage_enabled=_env_bool("ARIADNE_MCP_TRIAGE", False),
            )

            # Scheduler（异步批量维护）：批大小与触发阈值均可调，避免把调好的
            # 数字写死在启动处（此前 `ScheduleConfig()` 无参，改配置只能改代码）。
            config = ScheduleConfig(
                idle_timeout=_env_float("ARIADNE_MCP_IDLE_TIMEOUT", 90.0),
                max_batch_rounds=_env_int("ARIADNE_MCP_MAX_BATCH_ROUNDS", 10),
                proactive_entry_threshold=_env_int("ARIADNE_MCP_PROACTIVE_ENTRY", 3),
                proactive_batch_size=_env_int("ARIADNE_MCP_PROACTIVE_BATCH", 6),
                auto_skip_threshold=_env_int("ARIADNE_MCP_AUTO_SKIP", 5),
            )
            scheduler_instance = MaintenanceScheduler(
                dba=dba_instance,
                config=config,
            )

            # 完整检索链路（跳转轴 + 目的回归 + 寻峰终止），失败不影响 DBA 维护
            if embeddings is not None:
                try:
                    from dba_pipeline.llm.inference import InferenceEngine
                    from dba_pipeline.retrieval.retriever import PurposeDrivenRetriever

                    # 启动时把当前图节点灌入向量存储（仅在索引为空时）
                    if vector_store.store is None:
                        mem_ids = [
                            nid for nid in graph.graph.nodes()
                            if graph.graph.nodes[nid].get("content")
                        ]
                        contents = [graph.graph.nodes[nid].get("content") for nid in mem_ids]
                        if mem_ids:
                            vector_store.add_memories(mem_ids, contents)

                    inference = InferenceEngine(llm)
                    path_tracker = PathTracker()
                    retriever_instance = PurposeDrivenRetriever(
                        llm=llm,
                        embeddings=embeddings,
                        graph=graph,
                        vector_store=vector_store,
                        inference=inference,
                        path_tracker=path_tracker,
                        # 论文 Alg.1 第 10–11 步：μ_h 超过峰值后 h−h* > patience 即停。
                        # 旧实现的 min_delta + 回升重置会让停止点比论文晚。
                        peak_strict=True,
                    )
                    vector_ready = vector_store.store is not None
                except Exception as e:
                    print(f"[DBA MCP] 检索链路初始化失败（检索不可用）: {e}", file=sys.stderr)

            print(f"[DBA MCP] DBA 管线就绪: LLM={args.llm_model}, "
                  f"检索={'P链路' if retriever_instance else '未启用'}", file=sys.stderr)
        except Exception as e:
            print(f"[DBA MCP] DBA 管线初始化失败: {e}", file=sys.stderr)
            print("错误: DBA 管线是核心功能，初始化失败将退出（避免带病启动）", file=sys.stderr)
            sys.exit(1)

    # 知识层 rerank：独立开关，不读取也不回落 ALM_RERANK
    reranker = None
    if os.environ.get("ARIADNE_MCP_RERANK", "0").strip().lower() not in (
        "", "0", "false", "no", "off",
    ):
        try:
            from dba_pipeline.rerank import Reranker
            reranker = Reranker.from_env()
            if reranker is None:
                print("[DBA MCP] ARIADNE_MCP_RERANK=1 但 rerank 端点/密钥不完整，"
                      "知识层不重排", file=sys.stderr)
        except Exception as e:
            print(f"[DBA MCP] rerank 初始化失败（知识层不重排）: {e}", file=sys.stderr)

    params_path = args.params or params_mod.params_path_for(args.yaml)
    dba_server = DBAServer(graph, yaml_path=args.yaml,
                           dba=dba_instance, scheduler=scheduler_instance,
                           retriever=retriever_instance, vector_store=vector_store,
                           lock=graph_lock, params_path=params_path,
                           reranker=reranker)
    print(f"[DBA MCP] 运行时参数: {params_path}"
          f"{'' if os.path.exists(params_path) else '（尚未创建，用默认值）'}", file=sys.stderr)

    # 完整恢复 checkpoint（如果指定）
    if args.restore_dir and dba_instance:
        try:
            dba_instance.restore_checkpoint(args.restore_dir)
            if scheduler_instance:
                sched_path = os.path.join(args.restore_dir, "scheduler_state.json")
                if os.path.exists(sched_path):
                    with open(sched_path, encoding="utf-8") as f:
                        scheduler_instance.load_state(json.load(f))
            dba_server._next_node_id = dba_server._compute_next_id()
            # 同步向量库：若 checkpoint 未含可用向量分片，以恢复后的图谱为准重建
            # （不能只判断 faiss_index 目录存在：空/无分片目录同样需要重建）
            restore_shards = os.path.join(args.restore_dir, "faiss_index", "vectors")
            has_restore_shards = os.path.isdir(restore_shards) and any(
                name.endswith(".npz") for name in os.listdir(restore_shards)
            )
            if vector_store is not None and not has_restore_shards:
                mem_ids = [
                    nid for nid in graph.graph.nodes()
                    if graph.graph.nodes[nid].get("content")
                ]
                if mem_ids:
                    vector_store.clear_vectors()
                    vector_store.add_memories(
                        mem_ids,
                        [graph.graph.nodes[nid].get("content") for nid in mem_ids],
                    )
            # 恢复结果必须立刻落回活图谱 YAML：否则内存已换成检查点图谱、磁盘仍是旧图，
            # 面板随后任意保存（mtime 变化）会触发 _reload_if_changed 用旧 YAML 覆盖恢复结果。
            with dba_server._lock:
                dba_server._save()
            print(f"[DBA MCP] 已从 checkpoint 恢复: {args.restore_dir}", file=sys.stderr)
        except Exception as e:
            print(f"[DBA MCP] checkpoint 恢复失败: {e}", file=sys.stderr)
            sys.exit(1)

    # 启动即对齐一次：把向量库与磁盘图谱同步（面板可能在 MCP 上次运行期间改过图谱）
    if vector_store is not None:
        try:
            _sync = dba_server.reconcile_vectors(force=True)
            if _sync.get("added") or _sync.get("updated") or _sync.get("removed"):
                print(f"[DBA MCP] 向量库启动对齐: +{_sync.get('added')} "
                      f"~{_sync.get('updated')} -{_sync.get('removed')}", file=sys.stderr)
        except Exception as e:
            print(f"[DBA MCP] 向量库启动对齐失败（沿用现有索引）: {e}", file=sys.stderr)

    # P0: 启动调度器，维护完成后自动保存 YAML
    if scheduler_instance:
        def _on_maintenance_done(result):
            dba_server._save()
            # 维护本身也是"系统活动"：让空闲巡检重新计时，避免巡检和维护撞在同一段空闲里
            dba_server.touch(source="maintenance")

        scheduler_instance.on_maintenance_done = _on_maintenance_done
        # 维护（LLM 改图 + 落盘）整段放入跨进程写临界区，避免与 WebUI 面板相互覆盖
        scheduler_instance.maintain_context = dba_server.write_guard
        scheduler_instance.start()

    # 空闲巡检：只在没人用的时段跑，一有人来就让路。默认关闭（见 review_scheduler 模块说明）。
    review_scheduler = None
    review_cfg = ReviewConfig.from_env(
        maintenance_idle_timeout=scheduler_instance.config.idle_timeout
        if scheduler_instance else None
    )
    if review_cfg and dba_instance is not None:
        def _on_review(report):
            if report.get("skipped") or report.get("aborted"):
                return
            graph_report = report.get("graph") or {}
            summary = graph_report.get("duplicate_candidates")
            print(f"[DBA MCP] 空闲巡检完成: 候选重复对 {len(summary or [])} 组, "
                  f"raw 兜底待处理 {graph_report.get('raw_total', 0)} 个, "
                  f"核对批次 {len(report.get('sources') or [])} 批; 报告见 {review_scheduler.review_dir}",
                  file=sys.stderr)

        review_scheduler = IdleReviewScheduler(
            dba_server, review_cfg, yaml_path=args.yaml, on_report=_on_review)
        review_scheduler.start()
        print(f"[DBA MCP] 空闲巡检已启动: 空闲阈值 {review_cfg.idle_seconds:.0f}s, "
              f"最小间隔 {review_cfg.min_interval:.0f}s, 每轮核对 {review_cfg.max_batches} 批原文",
              file=sys.stderr)
    else:
        print("[DBA MCP] 空闲巡检已关闭（ARIADNE_REVIEW_IDLE=0）", file=sys.stderr)

    # 图谱切换监听：面板把「切到某图谱」写进共享指针文件，这里轮询并自切换
    switch_watcher = GraphSwitchWatcher(
        dba_server, args.yaml, interval=float(os.environ.get("ARIADNE_GRAPH_POLL") or 3.0)
    )
    switch_watcher.start()
    print(f"[DBA MCP] 图谱切换监听已启动（轮询 {switch_watcher.interval:.0f}s，"
          f"图谱库目录 {graphlib.graph_dir(args.yaml)}）", file=sys.stderr)

    server = create_mcp_server(dba_server)

    _print_status(graph=graph, dba=dba_instance, retriever=retriever_instance,
                  vector_ready=vector_ready, args=args)

    try:
        if args.sse:
            import asyncio
            try:
                store = webauth.AuthStore.load_or_create(args.yaml)
            except RuntimeError as e:
                print(f"错误: {e}", file=sys.stderr)
                sys.exit(1)
            token = webauth.load_bearer_token()
            print(f"[DBA MCP] SSE 模式: http://{args.host}:{args.port}/sse  "
                  f"(鉴权: 开启，用户 {store.user}"
                  f"{'，另有 Bearer Token' if token else ''})", file=sys.stderr)
            if store.must_change:
                print("提示: 凭据仍是初始密码，请先在 WebUI 面板改密，再让客户端接入 MCP",
                      file=sys.stderr)
            warning = webauth.backdoor_warning(webauth.load_backdoor())
            if warning:
                print(warning, file=sys.stderr)
            asyncio.run(run_sse(server, args.host, args.port, store))
        else:
            import asyncio
            print("[DBA MCP] stdio 模式", file=sys.stderr)
            asyncio.run(run_stdio(server))
    finally:
        # 优雅退出：先停空闲巡检（它可能正在调 LLM），再 flush 调度器缓冲中的对话
        if switch_watcher:
            switch_watcher.stop()
        if review_scheduler:
            review_scheduler.stop()
        if scheduler_instance:
            scheduler_instance.stop()


if __name__ == "__main__":
    main()
