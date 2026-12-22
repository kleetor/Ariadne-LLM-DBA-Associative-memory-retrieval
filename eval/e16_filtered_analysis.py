# -*- coding: utf-8 -*-
"""E16：被过滤节点的内容/结构分析（节点级，不调用 judge）。

对同一批 70 条查询，比较默认 τ=0.30 与若干生效档位下的输出差集：
- 被过滤节点中有多少 gold_expected 命中；
- 被过滤节点的类型/度数/因果边/介数/与保留节点的邻接关系；
- 抽样查看被过滤节点的正文，判断是否属于故事的关键组成。

输出：eval/outputs/e16_fine/filtered_nodes.json
用法：python -m eval.e16_filtered_analysis
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import networkx as nx  # noqa: E402
import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
OUT = "eval/outputs/e16_fine/filtered_nodes.json"
CACHE = "eval/outputs/e16_fine/_query_cache.pkl"
DEFAULT_TAU = 0.30
LEVELS = [0.42, 0.45, 0.466, 0.499, 0.533, 0.55, 0.60]


def _gold_set(q: Dict[str, Any]) -> set:
    g = q.get("gold_expected") or []
    if isinstance(g, dict):
        out = set()
        for v in g.values():
            if isinstance(v, list):
                out.update(str(x) for x in v)
            elif v is not None:
                out.add(str(v))
        return out
    if isinstance(g, str):
        return {g}
    return {str(x) for x in g}


def _one(retriever, q: Dict[str, Any]) -> Dict[str, Any]:
    res = retriever.retrieve(q["text"], purpose=list(q["purposes"]))
    hh = res.get("hop_history") or []
    info: Dict[str, Dict[str, Any]] = {}
    for h in hh:
        hop = int(h.get("hop") or 0)
        for c in h.get("candidates") or []:
            cid = str(c.get("id") or "")
            if not cid:
                continue
            cur = info.get(cid)
            if cur is None or float(c.get("combined_score") or 0) > float(cur.get("combined_score") or 0):
                rt = c.get("rel_type")
                info[cid] = {
                    "first_hop": hop,
                    "purpose_score": (float(c.get("purpose_score")) if c.get("purpose_score") is not None else None),
                    "combined_score": (float(c.get("combined_score")) if c.get("combined_score") is not None else None),
                    "from": str(c.get("from")) if c.get("from") is not None else None,
                    "rel_type": str(getattr(rt, "value", rt)) if rt is not None else None,
                    "is_reverse": bool(c.get("is_reverse")) if c.get("is_reverse") is not None else None,
                }
    ids = [str(m[0]) for m in res.get("peak_memories") or []]
    return {"ids": ids, "info": info, "res": res}


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 被过滤节点分析（no judge）")
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--vector-cache-key", default="comprehensive")
    ap.add_argument("--levels", nargs="*", type=float, default=LEVELS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--refresh-cache", action="store_true")
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    with open(ROOT / args.queries, encoding="utf-8") as f:
        qs = yaml.safe_load(f)["queries"]
    qs = [q for q in qs if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]

    cache_path = ROOT / args.cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: Dict[str, Any] = {}
    if cache_path.exists() and not args.refresh_cache:
        try:
            cache = pickle.loads(cache_path.read_bytes())
        except Exception:
            cache = {}

    _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.vector_cache_key)
    G: nx.DiGraph = retriever.graph.graph
    deg = {str(n): int(G.degree(n)) for n in G.nodes()}
    try:
        bc = nx.betweenness_centrality(G, normalized=True)
    except Exception:
        bc = {n: 0.0 for n in G.nodes()}
    causal_inc = set()
    for u, v, d in G.edges(data=True):
        rt = str(d.get("rel_type") or d.get("relationship") or "").upper()
        if "CAUSAL" in rt:
            causal_inc.add(str(u))
            causal_inc.add(str(v))

    def node_type(nid: str) -> str:
        try:
            t = retriever.graph.get_node_type(nid)
            return getattr(t, "value", str(t))
        except Exception:
            return str(G.nodes.get(nid, {}).get("type", "?"))

    def content(nid: str) -> str:
        try:
            return str(retriever.graph.get_content(nid) or "")
        except Exception:
            return ""

    orig_get = retriever.purpose_model.get_purpose_vector
    orig_search = retriever.vector_store.search
    t0 = time.time()

    rows = []
    for qi, q in enumerate(qs, 1):
        qid = str(q["id"])
        key = qid
        if key not in cache:
            pvec = orig_get(list(q["purposes"]))
            sres = orig_search(q["text"], k=5)
            cache[key] = {"pvec": pvec, "search": sres}
            cache_path.write_bytes(pickle.dumps(cache))
        pvec = cache[key]["pvec"]
        sres = cache[key]["search"]
        retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pvec: _pv
        retriever.vector_store.search = lambda query, k=5, _res=sres, **kw: _res

        # default
        retriever.purpose_filter_threshold = DEFAULT_TAU
        retriever.purpose_filter_percentile = 0.0
        retriever.purpose_filter_sigma = 0.0
        retriever.purpose_filter_floor = 0.0
        d = _one(retriever, q)
        ids0 = d["ids"]
        set0 = set(ids0)
        gold = _gold_set(q)
        gold0 = set0 & gold

        lv_rows = {}
        for tau in args.levels:
            retriever.purpose_filter_threshold = float(tau)
            r = _one(retriever, q)
            ids_t = set(r["ids"])
            lost = sorted(set0 - ids_t)
            gained = sorted(ids_t - set0)
            lost_gold = sorted(set(lost) & gold)
            lv_rows[str(tau)] = {
                "n_out": len(r["ids"]),
                "lost": lost,
                "gained": gained,
                "lost_gold": lost_gold,
                "gold_recall": (len(ids_t & gold) / len(gold)) if gold else None,
                "kept_set": ids_t,
                "info_map": r["info"],
            }
        rows.append({
            "qid": qid, "category": q.get("category", ""), "query": q["text"],
            "gold": sorted(gold), "ids0": ids0, "info0": d["info"],
            "gold0": sorted(gold0), "levels": lv_rows,
        })
        if qi % 10 == 0 or qi == len(qs):
            print(f"[filtered] {qi}/{len(qs)} {qid} ({time.time()-t0:.0f}s)", flush=True)

    retriever.purpose_model.get_purpose_vector = orig_get
    retriever.vector_store.search = orig_search

    # ---- aggregate per level ----
    agg: Dict[str, Any] = {}
    high_bc_thr = sorted(bc.values())[int(len(bc) * 0.75)] if bc else 0.0
    high_deg_thr = sorted(deg.values())[int(len(deg) * 0.75)] if deg else 0
    base_deg = []
    base_bc = []
    base_types = Counter()
    for row in rows:
        for nid in row["ids0"]:
            base_deg.append(deg.get(nid, 0))
            base_bc.append(float(bc.get(nid, 0)))
            base_types[node_type(nid)] += 1
    base_n = len(base_deg)
    base_high_deg = sum(1 for x in base_deg if high_deg_thr > 0 and x >= high_deg_thr)
    base_high_bc = sum(1 for x in base_bc if high_bc_thr > 0 and x >= high_bc_thr)
    base_stats = {
        "base_nodes": base_n,
        "base_degree_mean": round(statistics.mean(base_deg), 2) if base_deg else None,
        "base_high_degree_share": round(base_high_deg / base_n, 3) if base_n else None,
        "base_high_centrality_share": round(base_high_bc / base_n, 3) if base_n else None,
        "base_types": dict(base_types.most_common()),
        "high_degree_threshold": high_deg_thr,
        "high_centrality_threshold": round(float(high_bc_thr), 4),
    }
    for tau in args.levels:
        k = str(tau)
        n_lost = 0
        n_gained = 0
        qs_loss = 0
        qs_gold_loss = 0
        gold_hits0 = 0
        gold_hits_t = 0
        gold_lost = 0
        n_default = 0
        lost_types = Counter()
        lost_deg = []
        kept_deg = []
        lost_bc = []
        kept_bc = []
        lost_ps = []
        kept_ps = []
        lost_adj_kept = 0
        lost_causal = 0
        lost_high_bc = 0
        lost_high_deg = 0
        gold_lost_details = []
        sample_lost = []
        for row in rows:
            qid = row["qid"]
            info0 = row["info0"]
            lv = row["levels"][k]
            lost = lv["lost"]
            lost_set = set(lost)
            kept = lv["kept_set"]
            n_default += len(row["ids0"])
            n_lost += len(lost)
            n_gained += len(lv["gained"])
            if lost:
                qs_loss += 1
            gold = set(row["gold"])
            gold0 = set(row["gold0"])
            gold_hits0 += len(gold0)
            gold_hits_t += len(kept & gold)
            lg = set(lv["lost_gold"])
            gold_lost += len(lg)
            if lg:
                qs_gold_loss += 1
                for nid in sorted(lg):
                    inf = info0.get(nid, {})
                    gold_lost_details.append({
                        "qid": qid, "category": row["category"], "node": nid,
                        "type": node_type(nid), "content": content(nid),
                        "purpose_score": inf.get("purpose_score"),
                        "hop": inf.get("first_hop"), "rel_type": inf.get("rel_type"),
                        "degree": deg.get(nid, 0), "centrality": round(float(bc.get(nid, 0)), 4),
                        "tau": tau,
                    })
            # lost stats
            for nid in lost:
                inf = info0.get(nid, {})
                lost_types[node_type(nid)] += 1
                lost_deg.append(deg.get(nid, 0))
                lost_bc.append(float(bc.get(nid, 0)))
                if inf.get("purpose_score") is not None:
                    lost_ps.append(float(inf["purpose_score"]))
                neighbors = set(str(x) for x in G.predecessors(nid)) | set(str(x) for x in G.successors(nid))
                if neighbors & kept:
                    lost_adj_kept += 1
                if nid in causal_inc:
                    lost_causal += 1
                if float(bc.get(nid, 0)) >= high_bc_thr and high_bc_thr > 0:
                    lost_high_bc += 1
                if deg.get(nid, 0) >= high_deg_thr and high_deg_thr > 0:
                    lost_high_deg += 1
                sample_lost.append({
                    "qid": qid, "category": row["category"], "node": nid,
                    "type": node_type(nid), "content": content(nid),
                    "purpose_score": inf.get("purpose_score"),
                    "hop": inf.get("first_hop"), "rel_type": inf.get("rel_type"),
                    "degree": deg.get(nid, 0), "centrality": round(float(bc.get(nid, 0)), 4),
                    "adj_kept": bool(neighbors & kept),
                    "causal": nid in causal_inc,
                    "gold": nid in gold,
                })
            for nid in kept:
                kept_deg.append(deg.get(nid, 0))
                kept_bc.append(float(bc.get(nid, 0)))
                inf = info0.get(nid, {})
                if inf.get("purpose_score") is not None:
                    kept_ps.append(float(inf["purpose_score"]))
        agg[k] = {
            "tau": tau,
            "n_default_nodes": n_default,
            "n_lost": n_lost,
            "n_gained": n_gained,
            "queries_with_loss": qs_loss,
            "queries_losing_gold": qs_gold_loss,
            "gold_hits_default": gold_hits0,
            "gold_hits_at_tau": gold_hits_t,
            "gold_lost": gold_lost,
            "gold_lost_share_of_lost": round(gold_lost / n_lost, 4) if n_lost else None,
            "lost_purpose_mean": round(statistics.mean(lost_ps), 4) if lost_ps else None,
            "kept_purpose_mean": round(statistics.mean(kept_ps), 4) if kept_ps else None,
            "lost_degree_mean": round(statistics.mean(lost_deg), 2) if lost_deg else None,
            "kept_degree_mean": round(statistics.mean(kept_deg), 2) if kept_deg else None,
            "lost_high_degree_share": round(lost_high_deg / n_lost, 3) if n_lost else None,
            "lost_high_centrality_share": round(lost_high_bc / n_lost, 3) if n_lost else None,
            "lost_adjacent_to_kept_share": round(lost_adj_kept / n_lost, 3) if n_lost else None,
            "lost_causal_share": round(lost_causal / n_lost, 3) if n_lost else None,
            "lost_types": dict(lost_types.most_common()),
            "gold_lost_details": gold_lost_details,
            "sample_lost_top": sorted(sample_lost,
                                      key=lambda x: (-x["degree"], -(x["purpose_score"] or 0)))[:20],
        }

    out = {"meta": {"experiment": "E16/filtered-nodes", "default_tau": DEFAULT_TAU,
                    "levels": args.levels, "n_queries": len(qs),
                    "embedding": os.environ.get("EMBEDDING_MODEL")},
           "baseline": base_stats,
           "summary": agg}
    out_path = ROOT / args.out
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[filtered] wrote {out_path}")

    # console summary
    print("\n=== summary by tau ===")
    keys = ["n_lost", "n_gained", "queries_with_loss", "queries_losing_gold", "gold_lost",
            "lost_purpose_mean", "kept_purpose_mean", "lost_degree_mean", "kept_degree_mean",
            "lost_high_degree_share", "lost_high_centrality_share",
            "lost_adjacent_to_kept_share", "lost_causal_share"]
    print("tau\t" + "\t".join(keys) + "\tlost_types")
    for tau in args.levels:
        a = agg[str(tau)]
        print(f"{tau:.3f}\t" + "\t".join(str(a[x]) for x in keys) + f"\t{a['lost_types']}")
    print("\n=== gold lost details ===")
    for tau in args.levels:
        a = agg[str(tau)]
        if a["gold_lost"]:
            print(f"\n-- tau={tau}: gold_lost={a['gold_lost']} across {a['queries_losing_gold']} queries")
            for x in a["gold_lost_details"][:30]:
                print(f"  {x['qid']} {x['node']} [{x['type']}] ps={x['purpose_score']} hop={x['hop']} deg={x['degree']} | {x['content'][:70]}")
    print("\n=== sample high-degree lost nodes (tau=0.45 / 0.55) ===")
    for tau in [0.45, 0.55]:
        if str(tau) not in agg:
            continue
        print(f"\n-- tau={tau}")
        for x in agg[str(tau)]["sample_lost_top"][:12]:
            print(f"  {x['qid']} {x['node']} [{x['type']}] ps={x['purpose_score']} hop={x['hop']} deg={x['degree']} bc={x['centrality']} causal={x['causal']} gold={x['gold']} | {x['content'][:70]}")


if __name__ == "__main__":
    main()
