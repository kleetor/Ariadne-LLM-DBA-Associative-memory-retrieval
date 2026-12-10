# -*- coding: utf-8 -*-
"""多用户图上的峰值带对照：peak_only / band(.05) / band(.10) / full_union。

固定 τ=0.30、max_hops=5、patience=99；只改 peak_tolerance。
臂名匿名化为 臂A..臂D，label_map 保留真实对应。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import networkx as nx
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from eval.build_multiuser_smoke import PICK  # noqa: E402
from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

GOLD = "data/dba_eval/multiuser_gold.yaml"
QUERIES = "data/dba_eval/multiuser_queries.yaml"
OUT = "eval/outputs/band_participation/context_multiuser_peakband.json"
ARMS = [("peak_only", 0.0), ("band05", 0.05), ("band10", 0.10), ("full_union", 10.0)]
LABELS = ["臂A", "臂B", "臂C", "臂D"]
MAX_HOPS = 5


def ego_scope(g, subj):
    subs = {subj}
    for nid in g.nodes:
        if nid[0] != subj:
            continue
        for nb in g.neighbors(nid):
            if g.edges[nid, nb].get("type") == "social" and nb[0] in "ubcd":
                subs.add(nb[0])
    return sorted(subs) or [subj]


def main() -> int:
    _load_dotenv(ROOT / ".env")
    gold = yaml.safe_load(open(ROOT / GOLD, encoding="utf-8"))
    g = nx.Graph()
    for n in gold["nodes"]:
        g.add_node(n["id"])
    for e in gold["edges"]:
        g.add_edge(e["from"], e["to"], type=e["type"])
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}
    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    r.peak_tolerance_ratio = 0.0
    r.peak_finder.patience = 99

    rows = []
    for qid in PICK:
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
        systems, stats = {}, {}
        for (name, delta), label in zip(ARMS, LABELS):
            r.peak_finder.peak_tolerance = delta
            res = r.retrieve_with_story(str(q["text"]), seed_k=5, max_hops=MAX_HOPS,
                                        story=True, with_response=False,
                                        purpose=q.get("purposes"))
            systems[label] = {"story": (res.get("stories") or [""])[0], "peak_tolerance": delta}
            ids = [m for m, _ in (res.get("peak_memories") or [])]
            user_ids = [i for i in ids if i[0] in "ubcde"]
            stats[f"oos_{label}"] = round(
                sum(1 for i in user_ids if i[0] not in aset) / max(len(user_ids), 1), 3)
        rows.append({"query_id": qid, "category": q.get("category", ""), "query": q["text"],
                     "declared_user": declared, "intent_mode": q.get("intent_mode", "explicit"),
                     "allowed_subjects": allowed, "systems": systems,
                     "label_map": {name: label for (name, _), label in zip(ARMS, LABELS)},
                     "stats": stats})
        print(f"[pb] {qid} {declared} {allowed} "
              + " ".join(f"{lab}:oos={stats[f'oos_{lab}']:.2f}" for lab in LABELS), flush=True)

    p = ROOT / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"n": len(rows), "arms": dict(ARMS), "max_hops": MAX_HOPS},
                             "queries": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[pb] 已写 {p}（{len(rows)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
