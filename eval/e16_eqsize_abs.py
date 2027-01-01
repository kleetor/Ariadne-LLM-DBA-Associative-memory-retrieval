# -*- coding: utf-8 -*-
"""E16 补充：等规模四臂上下文（base / pct25 / pct50 / abs τ=0.499）。

在既有三臂等规模协议（`context_e16_mc1_eqsize.json`）上补绝对阈值 τ=0.499 一臂：
- 每题 target = min(base, pct25, pct50 原等规模目标, abs τ=0.499 自然输出节点数)；
- 四臂均以 `max_peak_nodes=target` 重新检索，再按 path 顺序硬截到 target、
  删去断边后重跑 StoryRank，保证四臂节点数严格一致；
- 逐题匿名打乱为 系统A..D，可直接交 judge_comprehensive.py。

用法：
    python -m eval.e16_eqsize_abs --limit 2
    python -m eval.e16_eqsize_abs
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
OLD_CTX = "eval/outputs/e16_fine/context_e16_mc1_eqsize.json"
GRID = "eval/outputs/e16_fine/grid_node_stats.json"
QCACHE = "eval/outputs/e16_fine/_query_cache.pkl"
OUT = "eval/outputs/e16_fine/context_e16_eqsize4.json"
ABS_TAU = 0.499
# (arm, kind, param)
ARMS = [("base", "base", None), ("pct25", "pct", 25), ("pct50", "pct", 50),
        ("tau0.499", "abs", ABS_TAU)]
LABELS = ["系统A", "系统B", "系统C", "系统D"]


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 等规模四臂上下文（含 abs τ=0.499）")
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--cache", default=QCACHE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--vector-cache-key", default="comprehensive")
    ap.add_argument("--embedding", default="BAAI/bge-m3")
    ap.add_argument("--floor", type=float, default=0.30)
    ap.add_argument("--min-candidates", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.environ["EMBEDDING_MODEL"] = args.embedding

    _load_dotenv(ROOT / ".env")
    with open(ROOT / args.queries, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]
    cache = pickle.loads((ROOT / args.cache).read_bytes())

    old = json.load(open(ROOT / OLD_CTX, encoding="utf-8"))
    old_rows = {str(r["query_id"]): r for r in old["queries"]}
    grid = json.load(open(ROOT / GRID, encoding="utf-8"))
    abs_rows = {str(r["qid"]): int(r["n_out"]) for r in grid["abs_per_query"][str(ABS_TAU)]}

    targets: Dict[str, int] = {}
    for q in qs:
        qid = str(q["id"])
        old_t = int(old_rows[qid]["equal_size_target"])
        targets[qid] = max(1, min(old_t, int(abs_rows[qid])))
    print(f"[eqsize4] queries={len(qs)} target mean={sum(targets.values())/len(targets):.2f} "
          f"(old mean={sum(int(old_rows[str(q['id'])]['equal_size_target']) for q in qs)/len(qs):.2f})",
          flush=True)

    results: Dict[str, Dict[str, Any]] = {a: {} for a, _, _ in ARMS}
    lock = threading.Lock()
    t0 = time.time()

    def gen(arm: str, kind: str, param) -> None:
        _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.vector_cache_key)
        if kind == "base":
            retriever.purpose_filter_percentile = 0.0
            retriever.purpose_filter_floor = 0.0
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = 0.30
        elif kind == "pct":
            retriever.purpose_filter_percentile = float(param)
            retriever.purpose_filter_floor = float(args.floor)
            retriever.purpose_filter_min_candidates = int(args.min_candidates)
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = 0.30
        else:
            retriever.purpose_filter_percentile = 0.0
            retriever.purpose_filter_floor = 0.0
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = float(param)
        for qi, q in enumerate(qs, 1):
            qid = str(q["id"])
            target = targets[qid]
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            retriever.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            res = retriever.retrieve_with_story(
                str(q["text"]), purpose=list(q["purposes"]),
                max_peak_nodes=int(target), with_response=False)
            path = res.get("path") or {"nodes": [], "edges": []}
            nodes = list(path.get("nodes") or [])[:target]
            kept = {str(n.get("id")) for n in nodes if isinstance(n, dict)}
            edges = [e for e in (path.get("edges") or [])
                     if str(e.get("from")) in kept and str(e.get("to")) in kept]
            out = retriever.inference.story_rank(str(q["text"]), {"nodes": nodes, "edges": edges})
            blk = {
                "story": str(out.get("story") or ""),
                "n_nodes": len(nodes),
                "n_candidates": res.get("total_candidates"),
                "degraded": bool(out.get("degraded")),
            }
            with lock:
                results[arm][qid] = blk
            if qi % 10 == 0 or qi == len(qs):
                print(f"[eqsize4] {arm} {qi}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)

    if args.workers <= 1:
        for a, k, p in ARMS:
            gen(a, k, p)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(ARMS))) as ex:
            list(ex.map(lambda a: gen(*a), ARMS))

    rows = []
    for q in qs:
        qid = str(q["id"])
        ordered = [a for a, _, _ in ARMS]
        random.Random(f"e16eq4:{qid}:42").shuffle(ordered)
        label_map = dict(zip(ordered, LABELS))
        systems = {label_map[a]: results[a][qid] for a in ordered}
        rows.append({
            "query_id": qid, "category": q.get("category", ""), "query": q["text"],
            "systems": systems, "label_map": label_map,
            "equal_size_target": targets[qid],
        })
    old_meta = old.get("meta") or {}
    payload = {
        "meta": {
            "experiment": "E16/eqsize4-with-abs499",
            "embedding": args.embedding,
            "source_ctx": OLD_CTX,
            "source_ctx_code": old_meta.get("source_ctx_code"),
            "base_ctx_code": old_meta.get("base_ctx_code"),
            "code": _git_head(),
            "arms": [a for a, _, _ in ARMS],
            "abs_tau": ABS_TAU,
            "pcts": {"base": None, "pct25": 25, "pct50": 50, "tau0.499": None},
            "floor": args.floor,
            "min_candidates": args.min_candidates,
            "rule": "per-query min(old equal_size_target, natural abs tau=0.499 n_nodes); all 4 arms rerun with max_peak_nodes=target + hard truncate + re-StoryRank",
            "n_queries": len(qs),
        },
        "queries": rows,
    }
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eqsize4] wrote {p}")
    for a, _, _ in ARMS:
        ns = [results[a][str(q["id"])]["n_nodes"] for q in qs]
        deg = sum(1 for q in qs if results[a][str(q["id"])]["degraded"])
        print(f"  {a}: mean_nodes={sum(ns)/len(ns):.2f} min={min(ns)} max={max(ns)} degraded={deg}")


if __name__ == "__main__":
    main()
