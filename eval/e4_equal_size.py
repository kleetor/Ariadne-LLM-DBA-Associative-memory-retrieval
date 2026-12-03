# -*- coding: utf-8 -*-
"""E4 等规模四维：把 purpose / structure 两批的条件截到同一节点数后重跑。

为什么需要
----------
E4 的四维差异可能只是“输出更长”。本脚本读 `context_e4_{purpose,structure}_current.json`
里各臂的节点数，按每题**三臂最小值**作为 target，重新检索并生成故事，使三臂等规模；
之后用同一套四维 judge 重判。这样“等规模下差异是否消失”才有可比性。

输出
----
`eval/outputs/e4/context_{purpose,structure}_equal_size.json`
（可直接交给 `judge_comprehensive`；逐题匿名 + label_map）

用法
----
    python -m eval.e4_equal_size --batch purpose
    python -m eval.e4_equal_size --batch structure
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.e4_ablation import (  # noqa: E402
    _NO_BAND_TOLERANCE,
    _PatchedBand,
    _PatchedJumpAxis,
    _random_purposes,
)
from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

BATCHES = {
    "purpose": ("full", "no_purpose", "random_purpose"),
    "structure": ("full", "no_jump_axis", "no_peak_band"),
}
CTX = {
    "purpose": "eval/outputs/e4/context_e4_purpose_current.json",
    "structure": "eval/outputs/e4/context_e4_structure_current.json",
}
OUT = {
    "purpose": "eval/outputs/e4/context_purpose_equal_size.json",
    "structure": "eval/outputs/e4/context_structure_equal_size.json",
}
QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
_LABELS = ["系统A", "系统B", "系统C"]


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _load_queries() -> Dict[str, Dict[str, Any]]:
    with open(ROOT / QUERIES, encoding="utf-8") as f:
        qs = yaml.safe_load(f)["queries"]
    return {str(q["id"]): q for q in qs if q.get("category") != "abstention"}


def _load_targets(path: str, conds: List[str]) -> Dict[str, Dict[str, int]]:
    """读 E4 current 上下文，按 label_map 还原条件，返回 {qid: {cond: n_nodes}}。"""
    with open(ROOT / path, encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for row in data.get("queries", []):
        inv = {lab: cond for cond, lab in (row.get("label_map") or {}).items()}
        vals = {}
        for label, block in (row.get("systems") or {}).items():
            cond = inv.get(label, label)
            if cond in conds:
                vals[cond] = int(block.get("n_nodes") or 0)
        if vals:
            out[str(row["query_id"])] = vals
    return out


def _run(retriever, graph, q: Dict[str, Any], cond: str, target: int,
         random_k: int = 3) -> Dict[str, Any]:
    kw: Dict[str, Any] = {"with_response": False, "max_peak_nodes": int(target)}
    ctx = None
    if cond == "full":
        kw["purpose"] = list(q["purposes"])
    elif cond == "no_purpose":
        kw["purpose_blind"] = True
    elif cond == "random_purpose":
        kw["purpose"] = _random_purposes(graph, str(q["id"]), random_k)
    elif cond == "no_jump_axis":
        kw["purpose"] = list(q["purposes"])
        ctx = _PatchedJumpAxis()
    elif cond == "no_peak_band":
        kw["purpose"] = list(q["purposes"])
        ctx = _PatchedBand(retriever, _NO_BAND_TOLERANCE)
    else:
        raise ValueError(cond)

    if ctx is None:
        res = retriever.retrieve_with_story(str(q["text"]), **kw)
    else:
        with ctx:
            res = retriever.retrieve_with_story(str(q["text"]), **kw)

    # `max_peak_nodes` 只截峰值候选，`select_core_nodes` 会把祖先补回 path，
    # 因此实际 path.nodes 仍可能超过 target。这里按 path 顺序硬截到 target，
    # 并过滤掉两端不都保留的边，保证三臂输出节点数严格一致。
    path = res.get("path") or {"nodes": [], "edges": []}
    nodes = list(path.get("nodes") or [])[:target]
    kept = {str(n.get("id")) for n in nodes if isinstance(n, dict)}
    edges = [e for e in (path.get("edges") or [])
             if str(e.get("from")) in kept and str(e.get("to")) in kept]
    out = retriever.inference.story_rank(str(q["text"]), {"nodes": nodes, "edges": edges})
    story = str(out.get("story") or "")
    return {"story": story, "n_nodes": len(nodes),
            "n_candidates": res.get("total_candidates"),
            "degraded": bool(out.get("degraded"))}


def main() -> None:
    ap = argparse.ArgumentParser(description="E4 等规模四维上下文")
    ap.add_argument("--batch", choices=["purpose", "structure"], required=True)
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--random-purpose-k", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    conds = list(BATCHES[args.batch])
    _load_dotenv(ROOT / ".env")
    qmap = _load_queries()
    targets = _load_targets(CTX[args.batch], conds)
    if args.limit:
        qmap = dict(list(qmap.items())[: args.limit])

    _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key="comprehensive")
    graph = retriever.graph

    print(f"[E4-eq] batch={args.batch} queries={len(qmap)} conds={conds} commit={_commit()}",
          flush=True)

    rows = []
    for qid, q in qmap.items():
        vals = targets.get(qid) or {}
        available = [v for c, v in vals.items() if c in conds and v > 0]
        if not available:
            print(f"  !! {qid} 缺少 E4 节点数，跳过", flush=True)
            continue
        target = max(1, min(available))
        blocks = {c: _run(retriever, graph, q, c, target, args.random_purpose_k)
                  for c in conds}

        shuffled = list(conds)
        random.Random(f"eq:{args.batch}:{qid}").shuffle(shuffled)
        label_map = dict(zip(shuffled, _LABELS))
        systems = {label_map[c]: blocks[c] for c in shuffled}
        rows.append({"query_id": qid, "category": q.get("category", ""),
                     "query": q["text"], "systems": systems,
                     "label_map": label_map, "equal_size_target": target})
        print(f"  {qid} target={target} " + " ".join(
            f"{c}={blocks[c]['n_nodes']}" for c in conds), flush=True)

    out_path = ROOT / (args.out or OUT[args.batch])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": {"experiment": f"E4-{args.batch}-equal-size", "code": _commit(),
                 "embedding": os.environ.get("EMBEDDING_MODEL"),
                 "source_ctx": CTX[args.batch], "conditions": conds,
                 "rule": "per-query min(n_nodes across conditions); all rerun with max_peak_nodes=target"},
        "queries": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[E4-eq] wrote {out_path}（{len(rows)} 条）")


if __name__ == "__main__":
    main()
