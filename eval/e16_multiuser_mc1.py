# -*- coding: utf-8 -*-
"""E16 多用户图 mc=1 judge 上下文：base / pct25 / pct50 / pct75。

协议沿用多用户 5 维评测：
- `multiuser_gold.yaml`（205 节点 / 350 边）+ 44 条 PICK；purposes 显式注入；
- seed_k=5、max_hops=5、patience=99、δ=0.10；
- base：默认 τ=.30、分位点关闭；pct25/50/75：percentile q，min_candidates=1，floor=.30。

用法：
    python -m eval.e16_multiuser_mc1 --limit 2
    python -m eval.e16_multiuser_mc1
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

import networkx as nx  # noqa: E402
import yaml  # noqa: E402

from eval.build_multiuser_peakband import ego_scope  # noqa: E402
from eval.build_multiuser_smoke import PICK  # noqa: E402
from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

GOLD = "data/dba_eval/multiuser_gold.yaml"
QUERIES = "data/dba_eval/multiuser_queries.yaml"
CACHE = "eval/outputs/e16_fine/_query_cache_multiuser.pkl"
OUT = "eval/outputs/e16_fine/context_e16_multiuser_mc1.json"
ARMS = [("base", None), ("pct25", 25), ("pct50", 50), ("pct75", 75)]
LABELS = ["系统A", "系统B", "系统C", "系统D"]


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 多用户 mc=1 judge 上下文")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--floor", type=float, default=0.30)
    ap.add_argument("--min-candidates", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.environ["EMBEDDING_MODEL"] = "BAAI/bge-m3"
    _load_dotenv(ROOT / ".env")

    gold = yaml.safe_load(open(ROOT / GOLD, encoding="utf-8"))
    g = nx.Graph()
    for n in gold["nodes"]:
        g.add_node(n["id"])
    for e in gold["edges"]:
        g.add_edge(e["from"], e["to"], type=e["type"])
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}
    pids = PICK[:args.limit] if args.limit else list(PICK)
    qs = [qmap[i] for i in pids]

    # 逐题 pvec/search 缓存（只做一次 embedding）
    cache_path = ROOT / CACHE
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache = pickle.loads(cache_path.read_bytes())
        except Exception:
            cache = {}
    t0 = time.time()
    if any(str(q["id"]) not in cache for q in qs):
        _, r0 = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
        orig_get = r0.purpose_model.get_purpose_vector
        orig_search = r0.vector_store.search
        for q in qs:
            qid = str(q["id"])
            if qid in cache:
                continue
            pv = orig_get(list(q.get("purposes") or []))
            sr = orig_search(q["text"], k=5)
            cache[qid] = {"pvec": pv, "search": sr}
            cache_path.write_bytes(pickle.dumps(cache))
            print(f"[mu] embedding {qid} ({time.time()-t0:.0f}s)", flush=True)
        r0.purpose_model.get_purpose_vector = orig_get
        r0.vector_store.search = orig_search

    arm_by_name = dict(ARMS)
    results: Dict[str, Dict[str, Any]] = {a: {} for a, _ in ARMS}
    lock = threading.Lock()

    def gen(arm: str, pct) -> None:
        _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
        r.peak_tolerance_ratio = 0.0
        r.peak_finder.patience = 99
        if pct is None:
            r.purpose_filter_percentile = 0.0
            r.purpose_filter_floor = 0.0
            r.purpose_filter_sigma = 0.0
            r.purpose_filter_threshold = 0.30
        else:
            r.purpose_filter_percentile = float(pct)
            r.purpose_filter_floor = float(args.floor)
            r.purpose_filter_min_candidates = int(args.min_candidates)
            r.purpose_filter_sigma = 0.0
            r.purpose_filter_threshold = 0.30
        for qi, q in enumerate(qs, 1):
            qid = str(q["id"])
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            r.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            r.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            res = r.retrieve_with_story(
                str(q["text"]), seed_k=5, max_hops=5, story=True,
                with_response=False, purpose=list(q.get("purposes") or []) or None)
            story = (res.get("stories") or [""])[0]
            ids = [m for m, _ in (res.get("peak_memories") or [])]
            with lock:
                results[arm][qid] = {"story": story, "n_nodes": len(ids), "ids": ids}
            if qi % 10 == 0 or qi == len(qs):
                print(f"[mu] {arm} {qi}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)

    if len(ARMS) <= 1 or args.workers <= 1:
        for a, p in ARMS:
            gen(a, p)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(ARMS))) as ex:
            list(ex.map(lambda ap: gen(*ap), ARMS))

    gold_ids_map = {str(q["id"]): list(q.get("gold_expected") or []) for q in qs}
    rows = []
    for q in qs:
        qid = str(q["id"])
        gold_ids = gold_ids_map[qid]
        if q.get("intent_mode") == "follow_up":
            declared, allowed, intent = "none", list(q.get("topic_participants") or ["u"]), "follow_up"
        elif q.get("b_class"):
            declared, allowed, intent = "none", ["e"], "explicit"
        else:
            declared = gold_ids[0][0] if gold_ids else "u"
            allowed = ego_scope(g, declared)
            intent = "explicit"
        aset = set(allowed)
        ordered = [a for a, _ in ARMS]
        random.Random(f"e16mu:{qid}:42").shuffle(ordered)
        label_map = dict(zip(ordered, LABELS))
        systems = {label_map[a]: {"story": results[a][qid]["story"]} for a in ordered}
        stats = {}
        for a, _ in ARMS:
            ids = results[a][qid]["ids"]
            user_ids = [i for i in ids if i[0] in "ubcde"]
            stats[f"n_{a}"] = len(ids)
            stats[f"oos_{a}"] = round(
                sum(1 for i in user_ids if i[0] not in aset) / max(len(user_ids), 1), 3)
        rows.append({
            "query_id": qid, "category": q.get("category", ""), "query": q["text"],
            "declared_user": declared, "intent_mode": intent, "allowed_subjects": allowed,
            "systems": systems, "label_map": label_map, "stats": stats,
        })
    payload = {
        "meta": {
            "experiment": "E16/multiuser-mc1",
            "embedding": "BAAI/bge-m3",
            "arms": [a for a, _ in ARMS],
            "pcts": {"base": None, "pct25": 25, "pct50": 50, "pct75": 75},
            "floor": args.floor, "min_candidates": args.min_candidates,
            "n": len(rows), "max_hops": 5, "patience": 99,
        },
        "queries": rows,
    }
    p = ROOT / args.out
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[mu] wrote {p}")
    for a, _ in ARMS:
        ns = [stats for row in rows for stats in [row["stats"][f"n_{a}"]]]
        oos = [row["stats"][f"oos_{a}"] for row in rows]
        print(f"  {a}: mean_nodes={sum(ns)/len(ns):.2f} mean_oos={sum(oos)/len(oos):.3f}")


if __name__ == "__main__":
    main()
