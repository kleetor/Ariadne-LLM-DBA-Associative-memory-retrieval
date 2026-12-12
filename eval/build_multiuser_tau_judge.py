# -*- coding: utf-8 -*-
"""τ 相对化的等量质量对照：绝对 τ=.45 vs 分位点 50。

节点网格显示两者输出量接近（abs .45 N≈32、pct50 N≈33），故在等量下比质量：
δ=10（关峰值带）、τ=.30/pct50、max_hops=5、patience=99、retrieve_with_story 自然构建。

用法：python -m eval.build_multiuser_tau_judge
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import networkx as nx
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from eval.build_multiuser_peakband import PICK, ego_scope  # noqa: E402
from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

GOLD = "data/dba_eval/multiuser_gold.yaml"
QUERIES = "data/dba_eval/multiuser_queries.yaml"
OUT = "eval/outputs/band_participation/context_multiuser_tau_judge.json"
SEED_K, MAX_HOPS = 5, 5
# (name, percentile, floor, sigma, threshold)
CONDS = [("abs0.45", 0.0, 0.0, 0.0, 0.45), ("pct50", 50.0, 0.0, 0.0, 0.30)]
LABELS = ["系统A", "系统B"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    gold = yaml.safe_load(open(ROOT / GOLD, encoding="utf-8"))
    g = nx.Graph()
    for n in gold["nodes"]:
        g.add_node(n["id"])
    for e in gold["edges"]:
        g.add_edge(e["from"], e["to"], type=e["type"])
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}
    ids = PICK[:args.limit] if args.limit else list(PICK)

    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    r.peak_finder.patience = 99
    r.peak_finder.peak_tolerance = 10.0
    r.peak_tolerance_ratio = 0.0
    r.purpose_filter_decay = 0.0
    r.purpose_filter_min_candidates = 10

    out_queries = []
    for qid in ids:
        q = qmap[qid]
        gold_ids = list(q.get("gold_expected") or [])
        if q.get("intent_mode") == "follow_up":
            declared, allowed = "none", list(q.get("topic_participants") or ["u"])
        elif q.get("b_class"):
            declared, allowed = "none", ["e"]
        else:
            declared = gold_ids[0][0] if gold_ids else "u"
            allowed = ego_scope(g, declared)
        purposes = list(q.get("purposes") or []) or None

        blocks, cond_stats = {}, {}
        for name, pct, floor, sigma, tau in CONDS:
            r.purpose_filter_percentile = pct
            r.purpose_filter_floor = floor
            r.purpose_filter_sigma = sigma
            r.purpose_filter_threshold = tau
            res = r.retrieve_with_story(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                        story=True, with_response=False, purpose=purposes)
            story = (res.get("stories") or [""])[0]
            path = res.get("path") or {}
            blocks[name] = {"story": story, "n_nodes": len(path.get("nodes") or [])}
            cond_stats[name] = {"n_nodes": len(path.get("nodes") or []),
                                "n_edges": len(path.get("edges") or []),
                                "story_chars": len(story)}
            print(f"[taujudge] {qid} {name} nodes={cond_stats[name]['n_nodes']} "
                  f"story={len(story)} degraded={res.get('story_degraded')}", flush=True)

        shuffled = list(CONDS)
        random.Random(f"tau:{qid}").shuffle(shuffled)
        label_map = {name: LABELS[i] for i, (name, _, _, _, _) in enumerate(shuffled)}
        out_queries.append({"query_id": qid, "category": q.get("category", ""),
                            "query": q["text"], "declared_user": declared,
                            "intent_mode": q.get("intent_mode", "explicit"),
                            "allowed_subjects": allowed,
                            "systems": {label_map[n]: blocks[n] for n, _, _, _, _ in CONDS},
                            "label_map": label_map, "cond_stats": cond_stats})

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"experiment": "purpose_tau_relative_vs_absolute",
                                      "n": len(out_queries), "delta": 10.0,
                                      "conds": [c[0] for c in CONDS],
                                      "note": "两臂逐题匿名打乱（seed tau:qid）"},
                             "queries": out_queries}, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    print(f"[taujudge] 已写 {p}（{len(out_queries)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
