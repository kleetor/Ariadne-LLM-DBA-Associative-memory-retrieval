# -*- coding: utf-8 -*-
"""按“人物节点邻域”重算多用户越界率（检索-only，不重跑故事/judge）。"""

from __future__ import annotations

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
        only_subj = declared if declared != "none" else (allowed[0] if allowed else "u")
        res = r.retrieve(str(q["text"]), seed_k=5, max_hops=5, purpose=q.get("purposes"))
        ids = [m for m, _ in (res.get("peak_memories") or [])]
        keep = [i for i in ids if i[0] == only_subj]
        aset = set(allowed)
        user_ids = [i for i in ids if i[0] in "ubcde"]
        user_keep = [i for i in keep if i[0] in "ubcde"]
        oos_full = sum(1 for i in user_ids if i[0] not in aset) / max(len(user_ids), 1)
        oos_only = sum(1 for i in user_keep if i[0] not in aset) / max(len(user_keep), 1)
        rows.append((qid, declared, allowed, len(ids), oos_full, len(keep), oos_only))
        print(f"{qid:5s} decl={declared:4s} allowed={allowed} "
              f"full={len(ids):3d}(user {len(user_ids):3d})/oos={oos_full:.2f} "
              f"only={len(keep):3d}/oos={oos_only:.2f}")

    n = len(rows)
    print(f"\nn={n} mean_oos_full={sum(r[4] for r in rows)/n:.3f} "
          f"mean_oos_only={sum(r[6] for r in rows)/n:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
