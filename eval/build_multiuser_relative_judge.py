# -*- coding: utf-8 -*-
"""收尾：相对 δ 与绝对 δ 在等输出量下的质量对照（两臂）。

节点网格显示 ratio .5 ≈ abs .02（N≈31）；abs .05 的 N≈50，对应 ratio≈.9。
故两臂取 abs0.05（δ=.05）与 ratio0.9（δ_eff=.9×spread），其余参数同 §4.5：
τ=.30、max_hops=5、patience=99、retrieve_with_story 自然构建。

产出：eval/outputs/band_participation/context_multiuser_relative_judge.json
然后：
    python -m eval.judge_multiuser --ctx <该文件> --out ..._qwen.json --model qwen3.8-flash
    python -m eval.recheck_equivalence  # 已加该对比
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
OUT = "eval/outputs/band_participation/context_multiuser_relative_judge.json"
SEED_K, MAX_HOPS = 5, 5
CONDS = [("abs0.05", 0.0, 0.05), ("ratio0.9", 0.9, 0.0)]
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
    r.purpose_filter_threshold = 0.30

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
        for name, ratio, delta in CONDS:
            r.peak_tolerance_ratio = ratio
            r.peak_finder.peak_tolerance = delta
            res = r.retrieve_with_story(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                        story=True, with_response=False, purpose=purposes)
            story = (res.get("stories") or [""])[0]
            path = res.get("path") or {}
            blocks[name] = {"story": story, "n_nodes": len(path.get("nodes") or [])}
            cond_stats[name] = {"n_nodes": len(path.get("nodes") or []),
                                "n_edges": len(path.get("edges") or []),
                                "story_chars": len(story)}
            print(f"[reljudge] {qid} {name} nodes={cond_stats[name]['n_nodes']} "
                  f"story={len(story)} degraded={res.get('story_degraded')}", flush=True)

        shuffled = list(CONDS)
        random.Random(f"rel:{qid}").shuffle(shuffled)
        label_map = {name: LABELS[i] for i, (name, _, _) in enumerate(shuffled)}
        out_queries.append({"query_id": qid, "category": q.get("category", ""),
                            "query": q["text"], "declared_user": declared,
                            "intent_mode": q.get("intent_mode", "explicit"),
                            "allowed_subjects": allowed,
                            "systems": {label_map[n]: blocks[n] for n, _, _ in CONDS},
                            "label_map": label_map, "cond_stats": cond_stats})

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"experiment": "relative_vs_absolute_delta", "n": len(out_queries),
                                      "conds": [c[0] for c in CONDS], "tau": 0.30,
                                      "note": "两臂逐题匿名打乱（seed rel:qid）"},
                             "queries": out_queries}, ensure_ascii=False, indent=2),
                 encoding="utf-8")
    print(f"[reljudge] 已写 {p}（{len(out_queries)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
