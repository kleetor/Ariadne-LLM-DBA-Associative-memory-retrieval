# -*- coding: utf-8 -*-
"""多用户 judge 小规模冒烟上下文构建。

选 6 条 query，每条形两臂：
  full          : 全图 PAR 输出（多用户）
  declared_only : 只保留 declared_user 主体的节点（单用户基线）
并带 declared_user / intent_mode / allowed_subjects（由 gold 图 1-hop 自动推导）。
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

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

GOLD = "data/dba_eval/multiuser_gold.yaml"
QUERIES = "data/dba_eval/multiuser_queries.yaml"
OUT = "eval/outputs/band_participation/context_multiuser_smoke.json"
PICK = ["q01", "q03", "q06", "q09", "q12", "q14", "q16", "q18", "q24",
        "q101", "q103", "q106", "q117", "q118",
        "q104", "q107", "q108", "q112",
        "q114", "q201"]


def main() -> int:
    _load_dotenv(ROOT / ".env")
    gold = yaml.safe_load(open(ROOT / GOLD, encoding="utf-8"))
    g = nx.Graph()
    for n in gold["nodes"]:
        g.add_node(n["id"], content=n["content"])
    for e in gold["edges"]:
        g.add_edge(e["from"], e["to"], type=e["type"])
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}

    def ego_scope(subj):
        """声明用户的 ego-network：本人 + 其节点经 SOCIAL 连到的其他主体。"""
        subs = {subj}
        for nid in g.nodes:
            if nid[0] != subj:
                continue
            for nb in g.neighbors(nid):
                if g.edges[nid, nb].get("type") == "social" and nb[0] in "ubcd":
                    subs.add(nb[0])
        return sorted(subs) or [subj]

    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    rows = []
    for qid in PICK:
        q = qmap[qid]
        gold_ids = list(q.get("gold_expected") or [])
        if q.get("intent_mode") == "follow_up":
            declared, allowed, intent = "none", list(q.get("topic_participants") or ["u"]), "follow_up"
        elif q.get("b_class"):
            declared, allowed, intent = "none", ["e"], "explicit"
        else:
            declared = gold_ids[0][0] if gold_ids else "u"
            allowed = ego_scope(declared)
            intent = "explicit"
        purposes = q.get("purposes") or None
        res = r.retrieve_with_story(str(q["text"]), seed_k=5, max_hops=5, story=True,
                                    with_response=False, purpose=purposes)
        full = (res.get("stories") or [""])[0]
        ids = [m for m, _ in (res.get("peak_memories") or [])]
        only_subj = declared if declared != "none" else (allowed[0] if allowed else "u")
        keep = [i for i in ids if i[0] == only_subj]
        only = ""
        if keep:
            path = r._build_path(keep, res.get("hop_history") or [])
            only = (r.inference.story_rank(str(q["text"]), path) or {}).get("story", "")
        rows.append({
            "query_id": qid, "category": q.get("category", ""), "query": q["text"],
            "declared_user": declared, "intent_mode": intent, "allowed_subjects": allowed,
            "systems": {"系统A": {"story": full}, "系统B": {"story": only}},
            "label_map": {"full": "系统A", "declared_only": "系统B"},
            "stats": {"n_full": len(ids), "n_only": len(keep),
                      "oos_full": round(sum(1 for i in ids if i[0] not in set(allowed)) / max(len(ids), 1), 3),
                      "oos_only": round(sum(1 for i in keep if i[0] not in set(allowed)) / max(len(keep), 1), 3)},
        })
        print(f"[smoke] {qid} declared={declared} allowed={allowed} "
              f"full={len(ids)} only={len(keep)} full_chars={len(full)} only_chars={len(only)}",
              flush=True)

    payload = {"meta": {"n": len(rows), "gold": GOLD, "queries": QUERIES,
                        "note": "6 条冒烟；full vs declared_only；6 维 rubric"},
               "queries": rows}
    p = ROOT / OUT
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[smoke] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
