# -*- coding: utf-8 -*-
"""多用户图 δ×τ 四臂 judge 上下文（P0-3 第一轮）。

沿用 P0-1 `build_tau_delta_judge.py` 的方法：τ∈{0.30,0.45} × δ∈{0.05,0.10}，
四臂逐题匿名打乱（seed 42），label_map 可还原。purposes 取自
multiuser_queries.yaml（全部自带），不触发内部推断。

产出：eval/outputs/band_participation/context_multiuser_taudelta.json
然后：
    python -m eval.judge_multiuser --ctx <该文件> --out ... --model qwen3.8-flash
    python -m eval.analyze_multiuser_taudelta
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
OUT = "eval/outputs/band_participation/context_multiuser_taudelta.json"
SEED_K, MAX_HOPS = 5, 5
CONDS = [("tau0.30_d0.05", 0.30, 0.05), ("tau0.30_d0.10", 0.30, 0.10),
         ("tau0.45_d0.05", 0.45, 0.05), ("tau0.45_d0.10", 0.45, 0.10)]
LABELS = ["系统A", "系统B", "系统C", "系统D"]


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
    r.peak_tolerance_ratio = 0.0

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
        aset = set(allowed)
        purposes = list(q.get("purposes") or []) or None

        blocks = {}
        cond_stats = {}
        for name, tau, delta in CONDS:
            r.purpose_filter_threshold = tau
            r.peak_finder.peak_tolerance = delta
            res = r.retrieve_with_story(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                        story=True, with_response=False, purpose=purposes)
            story = (res.get("stories") or [""])[0]
            path = res.get("path") or {}
            ids_out = [m for m, _ in (res.get("peak_memories") or [])]
            user_ids = [i for i in ids_out if i[0] in "ubcde"]
            cross = (sum(1 for i in user_ids if i[0] not in aset) / len(user_ids)
                     if user_ids else None)
            # 送 judge 的块只含故事与节点数（与 P0-1 同构）；跨主体占比等统计单独存，
            # 避免把评测指标泄漏进判分上下文。
            blocks[name] = {"story": story, "n_nodes": len(path.get("nodes") or [])}
            cond_stats[name] = {"cross_share": None if cross is None else round(cross, 3),
                                "n_nodes": len(path.get("nodes") or []),
                                "n_edges": len(path.get("edges") or []),
                                "story_chars": len(story)}
            print(f"[build] {qid} {name} nodes={cond_stats[name]['n_nodes']} "
                  f"story={len(story)} cross={cond_stats[name]['cross_share']} "
                  f"degraded={res.get('story_degraded')}", flush=True)

        shuffled = list(CONDS)
        random.Random(f"42:{qid}").shuffle(shuffled)
        label_map = {name: LABELS[i] for i, (name, _, _) in enumerate(shuffled)}
        systems = {label_map[name]: blocks[name] for name, _, _ in CONDS}
        out_queries.append({"query_id": qid, "category": q.get("category", ""),
                            "query": q["text"],
                            "declared_user": declared,
                            "intent_mode": q.get("intent_mode", "explicit"),
                            "allowed_subjects": allowed,
                            "systems": systems, "label_map": label_map,
                            "cond_stats": cond_stats})

    payload = {"meta": {"experiment": "multiuser_tau_x_delta", "n": len(out_queries),
                        "conds": [c[0] for c in CONDS], "seed_k": SEED_K,
                        "max_hops": MAX_HOPS,
                        "note": "四臂逐题匿名打乱（seed 42）；label_map 可还原"},
               "queries": out_queries}
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] 已写 {p}（{len(out_queries)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
