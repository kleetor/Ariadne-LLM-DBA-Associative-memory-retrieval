# SPDX-License-Identifier: AGPL-3.0-only

"""
异步维护调度器：限流器，阻止 LLM 逐条处理记忆。

触发出口：
  - 被动出口：空闲超时（用户挂机）、会话结束（意外关闭）
  - 主动出口：DBA 累积判定 E 次"需要维护"后，缓冲区积累 B 条 → 触发一次
  - 自动跳过：连续跳过 A 次后，不再调用 LLM，直接清空缓冲区

与 DBA 判断的配合：
  DBA 判"需要维护" → 计入 meaningful_count → 达到 E 后进入主动模式
  DBA 判"跳过"     → 不计入，连续 A 次后进入自动跳过模式
  主动模式下也不逐条触发，而是积累 B 条后再放行

核心设计：调度器是限流器而非加速器。
  - 被动模式：只靠空闲/会话结束触发
  - 主动模式：不等空闲，批量 B 条触发
  - 自动跳过：连续空转太多 → 直接跳过，不再浪费 LLM 调用
"""

import threading
import time
import logging
from contextlib import nullcontext
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass
from enum import Enum, auto

logger = logging.getLogger(__name__)


class TriggerReason(Enum):
    PROACTIVE = auto()    # 主动模式批量
    IDLE_TIMEOUT = auto() # 空闲超时
    MANUAL = auto()       # 手动触发（`flush_now` / 退出时 flush）


@dataclass
class ScheduleConfig:
    """调度配置"""

    # 空闲触发器：用户停止对话超过此秒数后触发（0=关闭）
    idle_timeout: float = 90.0

    # 最大合并轮数：单次维护最多合并多少轮对话
    max_batch_rounds: int = 10

    # ── 主动模式 ──
    # DBA 累积判定"需要维护"多少次后，进入主动模式
    proactive_entry_threshold: int = 3
    # 主动模式下缓冲区积累多少条对话后触发一次维护
    proactive_batch_size: int = 6

    # ── 自动跳过 ──
    # DBA 连续判定"跳过"多少次后，不再调用 LLM，直接清空缓冲区
    auto_skip_threshold: int = 5


def _op_action(op) -> str:
    """取 op 的动作（`action` 省略即 create）；非 dict 畸形项视为空动作。"""
    if not isinstance(op, dict):
        return ""
    return op.get("action") or "create"


def _format_round(ts_ms: Optional[int], conversation: str) -> str:
    """给单轮对话加上到达时间前缀。

    调度器在入队时就知道每轮的到达时刻，批量合并时不该把它丢掉：时间前缀进入
    抽取输入，LLM 才能区分"这一轮 vs 那一轮"（与 ALM 侧 `[role@ts] content`
    的做法同类；方括号内是元信息，不会被写进节点内容）。

    说话人不在这一层注入：它属于原文层属性（谁说了这句话），由 source_store
    从对话文本的 `[昵称]` 标注中提取，不参与节点归属。
    """
    if not ts_ms:
        return conversation
    # 精确到秒：一批最多跨 idle_timeout（默认 90s），只到分钟会把同批各轮压成同一个串
    stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts_ms / 1000))
    return f"[{stamp}] {conversation}"


class MaintenanceScheduler:
    """记忆图谱异步维护调度器

    使用方式：
        scheduler = MaintenanceScheduler(dba, config)
        scheduler.start()
        scheduler.on_conversation("user: 今天好累...")
        scheduler.stop()

    没有 `on_session_end`：MCP 协议里不存在"会话结束"这一事件——stdio 模式没有
    会话边界（进程退出时才结束），SSE 模式也无法把客户端断连映射成可靠的
    "这一轮对话说完了"。真正的落库时机靠 `idle_timeout` 与 `stop()`（退出时
    flush 剩余缓冲）；调用方若确知会话结束，可直接调 `flush_now()`。
    """

    def __init__(
        self,
        dba,
        config: ScheduleConfig = None,
        on_maintenance_done: Optional[Callable] = None,
        maintain_context: Optional[Callable] = None,
    ):
        self.dba = dba
        self.config = config or ScheduleConfig()
        self.on_maintenance_done = on_maintenance_done
        # 可选：返回上下文管理器的工厂，用于把「维护 + 落盘」整段放入跨进程写临界区
        # （如 DBAServer.write_guard），避免与 WebUI 面板的写入相互覆盖。
        self.maintain_context = maintain_context

        self._buffer: List[Tuple[Optional[int], str]] = []
        self._lock = threading.Lock()

        self._last_conversation_time: float = 0.0
        self._flushing: bool = False
        self._pending_flush: bool = False
        self._running: bool = False
        # stop() 已开始排空：_on_flush_done 不再自动起新线程（由 stop 的循环按剩余缓冲续触发）
        self._stopping: bool = False

        self._meaningful_count: int = 0
        self._consecutive_skips: int = 0

        self._idle_timer: Optional[threading.Timer] = None
        self._worker_thread: Optional[threading.Thread] = None

        self.stats = {
            "total_flushes": 0,
            "total_maintenances": 0,
            "total_skipped": 0,
            "total_auto_skipped": 0,
            "total_conversations": 0,
            "proactive_triggers": 0,
            "passive_triggers": 0,
            "trigger_reasons": {},
        }

    # ---- 公共接口 ----

    def on_conversation(self, conversation: str):
        """对话完成后调用。入队即记录到达时间（Unix 毫秒）。"""
        with self._lock:
            self._buffer.append((int(time.time() * 1000), conversation))
            self._last_conversation_time = time.time()
            self.stats["total_conversations"] += 1
            self._cancel_idle_timer()

            if self._is_proactive():
                self._trigger(TriggerReason.PROACTIVE)
                return

            self._start_idle_timer()

    def flush_now(self):
        with self._lock:
            self._trigger(TriggerReason.MANUAL)

    def start(self):
        self._running = True
        self._stopping = False
        logger.info(
            f"MaintenanceScheduler 启动: "
            f"idle={self.config.idle_timeout}s, "
            f"entry={self.config.proactive_entry_threshold}, "
            f"batch={self.config.proactive_batch_size}, "
            f"auto_skip={self.config.auto_skip_threshold}"
        )

    def stop(self):
        self._running = False
        self._stopping = True
        self._cancel_idle_timer()
        # 循环排空：等待在途维护结束，若期间还有缓冲则继续触发并等待，
        # 直到缓冲清空；避免旧实现只 join 当前 worker 而漏掉后续批次。
        deadline = time.monotonic() + 120.0
        attempts = 0
        while True:
            with self._lock:
                if self._flushing:
                    worker = self._worker_thread
                elif self._buffer:
                    if attempts >= 10:
                        logger.warning(
                            "[DBA 维护] stop(): 多次尝试后仍有 %d 轮缓冲未落库，停止等待",
                            len(self._buffer),
                        )
                        break
                    attempts += 1
                    self._trigger(TriggerReason.MANUAL)
                    worker = self._worker_thread
                else:
                    worker = None
                    break
            if worker is None:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                with self._lock:
                    left = len(self._buffer)
                logger.warning(
                    "[DBA 维护] stop(): 等待维护落库超时（120s），仍有 %d 轮缓冲未落库", left
                )
                break
            worker.join(timeout=remaining)
        logger.info(
            f"MaintenanceScheduler 停止: "
            f"{self.stats['total_conversations']} 对话, "
            f"{self.stats['total_flushes']} 批 "
            f"(有效{self.stats['total_maintenances']}, "
            f"跳过{self.stats['total_skipped']}, "
            f"自动跳过{self.stats['total_auto_skipped']})"
        )

    # ---- 状态持久化 ----

    def save_state(self) -> dict:
        """导出调度器运行时状态"""
        return {
            "_buffer": [[ts, text] for ts, text in self._buffer],
            "_meaningful_count": self._meaningful_count,
            "_consecutive_skips": self._consecutive_skips,
            "stats": dict(self.stats),
        }

    def load_state(self, state: dict):
        """恢复调度器运行时状态（兼容旧格式：纯文本列表，无到达时间）"""
        buffer_: List[Tuple[Optional[int], str]] = []
        for item in state.get("_buffer", []):
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                ts, text = item[0], item[1]
                buffer_.append((int(ts) if ts else None, str(text)))
            else:
                buffer_.append((None, str(item)))
        self._buffer = buffer_
        self._meaningful_count = state.get("_meaningful_count", 0)
        self._consecutive_skips = state.get("_consecutive_skips", 0)
        if "stats" in state:
            for k in self.stats:
                self.stats[k] = state["stats"].get(k, self.stats[k])

    # ---- 内部方法 ----

    def _is_proactive(self) -> bool:
        """主动模式：已进入 + 缓冲够一批 + 不在维护中"""
        return (
            self.config.proactive_entry_threshold > 0
            and self._meaningful_count >= self.config.proactive_entry_threshold
            and not self._flushing
            and len(self._buffer) >= self.config.proactive_batch_size
        )

    def _trigger(self, reason: TriggerReason):
        if not self._buffer:
            return
        if self._flushing:
            self._pending_flush = True
            return

        conversations = self._buffer[:]
        self._buffer.clear()
        self._pending_flush = False
        self._flushing = True

        self.stats["total_flushes"] += 1
        self.stats["trigger_reasons"][reason.name] = \
            self.stats["trigger_reasons"].get(reason.name, 0) + 1

        if reason == TriggerReason.PROACTIVE:
            self.stats["proactive_triggers"] += 1
        else:
            self.stats["passive_triggers"] += 1

        self._worker_thread = threading.Thread(
            target=self._do_flush,
            args=(conversations, reason),
            daemon=True,
        )
        self._worker_thread.start()

    def _do_flush(self, conversations: List[Tuple[Optional[int], str]], reason: TriggerReason):
        """在跨进程写临界区内执行维护（若注入了 maintain_context）。

        必须整段覆盖「重载外部改动 → LLM 维护改图 → 落盘」，否则维护期间面板写入
        会被随后的 `_save()` 覆盖（丢失更新）。

        `maintain_context()` 的 `__enter__` 会取跨进程文件锁（超时 300s）并做向量对账，
        这两步都可能抛异常。若在进入临界区时就失败，`_do_flush_locked` 根本不会执行，
        它 `finally` 里的 `_on_flush_done()` 也就不会跑 —— `_flushing` 会永久停在 True，
        此后所有维护只被标记、不再执行（缓冲区无限增长、切图永久报"仍有待维护会话"）。
        因此这里必须兜底复位。
        """
        guard = self.maintain_context() if self.maintain_context else nullcontext()
        try:
            with guard:
                self._do_flush_locked(conversations, reason)
        except Exception:
            logger.exception("[DBA 维护] 进入写临界区失败或维护异常逃逸")
            # `_do_flush_locked` 根本没跑（取锁失败等），这批对话尚未落任何库，
            # 必须退回缓冲区，否则就是静默丢写。
            self._requeue(conversations)
            if self._flushing:
                self._on_flush_done()

    def _do_flush_locked(self, conversations: List[Tuple[Optional[int], str]], reason: TriggerReason):
        batch_count = len(conversations)
        logger.info(
            f"[DBA 维护] {reason.name}, {batch_count} 轮, "
            f"连续跳过={self._consecutive_skips}"
        )

        # 失败路径要拿得到本批原文：这两个变量在截断/自动跳过分支之前就必须可用，
        # 否则异常时既无法兜底落库、也无法判断"到底有没有维护成功"。
        merged: Optional[str] = None
        batch_ts: Optional[int] = None
        maintained = False

        try:
            if batch_count > self.config.max_batch_rounds:
                logger.warning(f"截断 {batch_count} → {self.config.max_batch_rounds} 轮")
                dropped = conversations[:-self.config.max_batch_rounds]
                conversations = conversations[-self.config.max_batch_rounds:]
                # 被截断丢弃的早期轮次同样要兜底落库，否则是静默丢内容
                # （与下面的自动跳过分支同口径）
                dropped_merged = "\n\n".join(_format_round(ts, text) for ts, text in dropped)
                dropped_ts = next((ts for ts, _ in reversed(dropped) if ts), None)
                self.dba.store_raw(dropped_merged, timestamp=dropped_ts)
                # 兜底落库只改内存，需通知调用方落盘（否则后续失败/退出时丢失）
                self._notify_done({"raw_fallback": True, "reason": "truncated",
                                   "rounds": len(dropped)})

            # 自动跳过 — 连续空转太多，不再调用 LLM
            auto_skip = False
            if reason != TriggerReason.MANUAL:
                with self._lock:
                    if self._consecutive_skips >= self.config.auto_skip_threshold:
                        self.stats["total_auto_skipped"] += 1
                        auto_skip = True
            if auto_skip:
                # 自动跳过的本意是「省下一次 LLM 调用」，不是「永久关掉维护」：
                # 不在这里复位计数，`_consecutive_skips` 会一直 ≥ 阈值，此后每一批
                # 都被自动跳过（状态机卡死）。跳过一次即重新计数，让下一批回到
                # LLM 维护；若仍空转，再从 1 累计到阈值。
                with self._lock:
                    self._consecutive_skips = 0
                logger.info(
                    f"[DBA 维护] 自动跳过（连续 {self.config.auto_skip_threshold} 次空转），"
                    f"丢弃 {batch_count} 轮对话"
                )
                # 自动跳过的本意是「省下一次 LLM 调用」，不是「丢内容」——原文兜底
                # 落库后再返回。store_raw 内含网络嵌入，必须在
                # self._lock **之外**调用，否则会长时间阻塞所有需要该锁的公共入口。
                skipped_merged = "\n\n".join(
                    _format_round(ts, text) for ts, text in conversations
                )
                skipped_ts = next(
                    (ts for ts, _ in reversed(conversations) if ts), None
                )
                self.dba.store_raw(skipped_merged, timestamp=skipped_ts)
                # 兜底落库只改内存，必须显式通知调用方落盘；否则重启即丢。
                self._notify_done({"auto_skipped": True})
                return

            merged = "\n\n".join(_format_round(ts, text) for ts, text in conversations)
            # 节点时间戳按批次注入（取本批最后一轮到达时间）：抽取不产出"节点↔轮次"
            # 归属，逐轮回填无可靠依据；每轮的精确时间已通过上面的前缀进入抽取输入。
            batch_ts = next((ts for ts, _ in reversed(conversations) if ts), None)
            # 原文按轮次交给 DBA：开启原文落盘时保留每轮到达时间，便于溯源核对
            source_rounds = [{"ts": ts, "text": text} for ts, text in conversations]
            result = self.dba.maintain(merged, timestamp=batch_ts, source_rounds=source_rounds)

            # triage 判 SKIP、抽取空产出（no_ops/no_create）、create 全被拒
            # （create_rejected）时内容原本被静默丢弃（MCP 没有 ALM 的文档通道）。
            # 补一步原文兜底落库——判定与 ALM 的 `space._fallback_reason` 同口径。
            # 这**不**改变下面的空转判定：
            # 兜底不消耗 LLM，把"跳过"算成"有效"会让连续空转保护失效。
            fallback = self.dba.needs_raw_fallback(result)
            notified = False
            if fallback:
                # store_raw 失败会抛错：此时 maintained 仍为 False，外层 except 才会
                # 走重试/退回缓冲补偿（不能提前置真把失败吞掉）
                self.dba.store_raw(merged, timestamp=batch_ts)
                # 兜底成功也立即通知落盘：后续统计/回调若异常，已落库节点不至于只留在内存
                self._notify_done({"raw_fallback": True, "reason": fallback})
                notified = True
                logger.warning(f"[DBA 维护] 抽取未产出（{fallback}），已原文兜底落库")
            # 到这里本批内容已入图或已成功原文兜底：后续步骤异常不再重复兜底/退回
            maintained = True

            ops = result.get("ops", {})
            node_ops = ops.get("node_ops", [])
            edge_ops = ops.get("edge_ops", [])
            exec_res = result.get("result") or {}
            # 「有效维护」必须看**实际写入**，不能只看 LLM 输出了几条 op：
            # 一批 op 全部被校验拒绝 / 全部命中语义去重时，图没有任何变化，
            # 若仍计为有效，`_consecutive_skips` 会被清零、主动模式被误触发，
            # 连续空转保护随之失效。
            # 非 create 的 op（update / deprecate / fix_type）无法逐条归因，按"有动作"
            # 计入；但若被拒条数已达到 op 总数，说明这一批整体没落地，仍算跳过。
            node_applied = bool(exec_res.get("created_ids")) or any(
                _op_action(op) not in ("", "create") for op in node_ops
            )
            rejected = len(exec_res.get("skipped") or []) + len(exec_res.get("errors") or [])
            if rejected and rejected >= len(node_ops) + len(edge_ops):
                node_applied = False
            was_skipped = not node_applied and not edge_ops

            with self._lock:
                if was_skipped:
                    self._consecutive_skips += 1
                    self.stats["total_skipped"] += 1
                    logger.info(
                        f"[DBA 维护] 跳过（连续 {self._consecutive_skips} 次）"
                    )
                else:
                    self._consecutive_skips = 0
                    self.stats["total_maintenances"] += 1
                    self._meaningful_count += 1
                    # `action` 省略即 create（与 graph_builder._apply_*_op 同口径）
                    creates = sum(1 for op in node_ops if _op_action(op) == "create")
                    deprecates = sum(1 for op in node_ops if _op_action(op) == "deprecate")
                    logger.info(
                        f"[DBA 维护] 有效 ({self._meaningful_count}/{self.config.proactive_entry_threshold}): "
                        f"+{creates}节点 -{deprecates}废弃 "
                        f"+{len([o for o in edge_ops if _op_action(o) == 'create'])}边 "
                        f"-{len([o for o in edge_ops if _op_action(o) == 'delete'])}边"
                    )

            if not notified:
                self._notify_done(result)

        except Exception as e:
            logger.error(f"[DBA 维护] 失败: {e}", exc_info=True)
            # 维护中断时这批对话已经离开缓冲区，不补偿就是静默丢写。
            # 补偿顺序：① 原文兜底落库（内容仍可检索）；② 兜底本身也失败
            # （如 embedding 不可用）才退回缓冲区，等下一次触发重试。
            # 已经 `maintain` 成功、只是后续步骤（落盘回调等）抛错时不兜底——
            # 节点已在图中，再写一份原文等于重复入库。
            if not maintained:
                if merged is None:
                    merged = "\n\n".join(
                        _format_round(ts, text) for ts, text in conversations
                    )
                    batch_ts = next(
                        (ts for ts, _ in reversed(conversations) if ts), None
                    )
                try:
                    self.dba.store_raw(merged, timestamp=batch_ts)
                    # 兜底已写入内存图：必须通知落盘，否则退出即丢
                    self._notify_done({"raw_fallback": True, "reason": "maintenance_failed"})
                    logger.warning("[DBA 维护] 维护失败，已原文兜底落库")
                except Exception:
                    logger.exception("[DBA 维护] 原文兜底也失败，对话退回缓冲区")
                    self._requeue(conversations)
        finally:
            self._on_flush_done()

    def _requeue(self, conversations: List[Tuple[Optional[int], str]]):
        """把一批尚未落任何库的对话放回缓冲区头部（保持到达顺序）。

        调用方须保证这批对话已从缓冲区移出且没有被写入图谱/原文库，否则会重复入库。
        """
        if not conversations:
            return
        with self._lock:
            self._buffer = list(conversations) + self._buffer
            # 刷新活动时间并重启空闲计时：否则这批内容要等到下一次新对话才可能被重试
            self._last_conversation_time = time.time()
            self._cancel_idle_timer()
            self._start_idle_timer()

    def _notify_done(self, result: Dict):
        """通知调用方把兜底/维护结果落盘（回调失败只告警，不影响调用方收尾）。"""
        if not self.on_maintenance_done:
            return
        try:
            self.on_maintenance_done(result)
        except Exception:
            logger.exception("[DBA 维护] 落盘回调失败")

    def _on_flush_done(self):
        """维护完成后的清理"""
        with self._lock:
            self._flushing = False
            if not self._stopping and self._pending_flush and self._buffer:
                self._trigger(TriggerReason.PROACTIVE)

    def _start_idle_timer(self):
        if self.config.idle_timeout <= 0:
            return
        self._cancel_idle_timer()
        self._idle_timer = threading.Timer(self.config.idle_timeout, self._on_idle)
        self._idle_timer.daemon = True
        self._idle_timer.start()

    def _on_idle(self):
        with self._lock:
            if not self._running:
                return
            if time.time() - self._last_conversation_time >= self.config.idle_timeout and self._buffer:
                self._trigger(TriggerReason.IDLE_TIMEOUT)

    def _cancel_idle_timer(self):
        if self._idle_timer:
            self._idle_timer.cancel()
            self._idle_timer = None

    # ---- 状态查询 ----

    @property
    def buffer_size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def is_flushing(self) -> bool:
        with self._lock:
            return self._flushing

    @property
    def is_proactive(self) -> bool:
        with self._lock:
            return self._meaningful_count >= self.config.proactive_entry_threshold

    @property
    def meaningful_count(self) -> int:
        with self._lock:
            return self._meaningful_count

    @property
    def consecutive_skips(self) -> int:
        with self._lock:
            return self._consecutive_skips

    def get_stats(self) -> Dict:
        with self._lock:
            return dict(self.stats)
