# -*- coding: utf-8 -*-
"""多用户图上的深度扫描：max_hops=1/3/5，只 full 臂，记录每档越界率。"""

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
OUT = "eval/outputs/band_participation/context_multiuser_depth.json"
DEPTHS = [1, 3, 5]
DELTA = 0.10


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
    r.peak_finder.peak_tolerance = DELTA
    r.peak_tolerance_ratio = 0.0
    r.peak_finder.patience = 99  # 不早停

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
        stories, oos = {}, {}
        for k in DEPTHS:
            res = r.retrieve_with_story(str(q["text"]), seed_k=5, max_hops=k,
                                        story=True, with_response=False,
                                        purpose=q.get("purposes"))
            stories[k] = (res.get("stories") or [""])[0]
            ids = [m for m, _ in (res.get("peak_memories") or [])]
            user_ids = [i for i in ids if i[0] in "ubcde"]
            oos[k] = round(sum(1 for i in user_ids if i[0] not in aset) / max(len(user_ids), 1), 3)
        rows.append({"query_id": qid, "category": q.get("category", ""),
                     "query": q["text"], "declared_user": declared,
                     "intent_mode": q.get("intent_mode", "explicit"),
                     "allowed_subjects": allowed,
                     "systems": {f"hop{k}": {"story": stories[k], "max_hops": k} for k in DEPTHS},
                     "stats": {f"oos_hop{k}": oos[k] for k in DEPTHS}})
        print(f"[depth] {qid} {declared} {allowed} "
              + " ".join(f"hop{k}:oos={oos[k]:.2f}" for k in DEPTHS), flush=True)

    p = ROOT / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"n": len(rows), "depths": DEPTHS, "delta": DELTA},
                             "queries": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[depth] 已写 {p}（{len(rows)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
