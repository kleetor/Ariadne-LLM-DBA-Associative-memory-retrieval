# -*- coding: utf-8 -*-
"""E16 mc=1 同预算/等规模验证：base / pct25 / pct50 三臂上下文。

规则（对齐 E4 等规模口径）：
- 每题 target = min(base, pct25, pct50) 的原输出节点数；
- 三臂都以 `max_peak_nodes=target` 重新检索；
- `select_core_nodes` 会补回祖先，故再按 path 顺序硬截到 target 并删去断边，
  然后重新调用 StoryRank 生成故事，保证三臂节点数严格一致。

用法：
    python -m eval.e16_mc1_equal_size --limit 2
    python -m eval.e16_mc1_equal_size
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import random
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
SRC_CTX = "eval/outputs/e16_fine/context_e16_mc1.json"
QCACHE = "eval/outputs/e16_fine/_query_cache.pkl"
OUT = "eval/outputs/e16_fine/context_e16_mc1_eqsize.json"
ARMS = [("base", None), ("pct25", 25), ("pct50", 50)]
LABELS = ["系统A", "系统B", "系统C"]


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 mc=1 等规模三臂上下文")
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--src-ctx", default=SRC_CTX)
    ap.add_argument("--cache", default=QCACHE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--vector-cache-key", default="comprehensive")
    ap.add_argument("--embedding", default="BAAI/bge-m3")
    ap.add_argument("--floor", type=float, default=0.30)
    ap.add_argument("--min-candidates", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    os.environ["EMBEDDING_MODEL"] = args.embedding

    _load_dotenv(ROOT / ".env")
    with open(ROOT / args.queries, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]
    cache = pickle.loads((ROOT / args.cache).read_bytes())
    src = json.load(open(ROOT / args.src_ctx, encoding="utf-8"))
    src_rows = {str(r["query_id"]): r for r in src["queries"]}

    targets: Dict[str, int] = {}
    for q in qs:
        qid = str(q["id"])
        r = src_rows[qid]
        inv = {lab: arm for arm, lab in r["label_map"].items()}
        vals = []
        for lab, blk in r["systems"].items():
            arm = inv.get(lab, lab)
            if arm in [a for a, _ in ARMS]:
                vals.append(int(blk.get("n_nodes") or 0))
        targets[qid] = max(1, min(vals))
    print(f"[eqsize] queries={len(qs)} target mean={sum(targets.values())/len(targets):.2f}", flush=True)

    results: Dict[str, Dict[str, Any]] = {a: {} for a, _ in ARMS}
    lock = threading.Lock()
    t0 = time.time()

    def gen(arm: str, pct):
        _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.vector_cache_key)
        if pct is None:
            retriever.purpose_filter_percentile = 0.0
            retriever.purpose_filter_floor = 0.0
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = 0.30
        else:
            retriever.purpose_filter_percentile = float(pct)
            retriever.purpose_filter_floor = float(args.floor)
            retriever.purpose_filter_min_candidates = int(args.min_candidates)
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = 0.30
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
                print(f"[eqsize] {arm} {qi}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)

    if args.workers <= 1:
        for a, p in ARMS:
            gen(a, p)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(ARMS))) as ex:
            list(ex.map(lambda ap: gen(*ap), ARMS))

    rows = []
    for q in qs:
        qid = str(q["id"])
        ordered = [a for a, _ in ARMS]
        random.Random(f"e16eq:{qid}:42").shuffle(ordered)
        label_map = dict(zip(ordered, LABELS))
        systems = {label_map[a]: results[a][qid] for a in ordered}
        rows.append({
            "query_id": qid, "category": q.get("category", ""), "query": q["text"],
            "systems": systems, "label_map": label_map,
            "equal_size_target": targets[qid],
        })
    out = {
        "meta": {
            "experiment": "E16/mc1-equal-size",
            "embedding": args.embedding,
            "source_ctx": args.src_ctx,
            "arms": [a for a, _ in ARMS],
            "pcts": {"base": None, "pct25": 25, "pct50": 50},
            "floor": args.floor,
            "min_candidates": args.min_candidates,
            "rule": "per-query min(base,pct25,pct50) n_nodes; all rerun with max_peak_nodes=target + hard truncate + re-StoryRank",
            "n_queries": len(qs),
        },
        "queries": rows,
    }
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eqsize] wrote {p}")
    for a, _ in ARMS:
        ns = [results[a][str(q['id'])]["n_nodes"] for q in qs]
        deg = sum(1 for q in qs if results[a][str(q['id'])]["degraded"])
        print(f"  {a}: mean_nodes={sum(ns)/len(ns):.2f} degraded={deg}")


if __name__ == "__main__":
    main()
