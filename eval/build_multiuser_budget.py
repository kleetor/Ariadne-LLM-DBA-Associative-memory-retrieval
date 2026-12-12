# -*- coding: utf-8 -*-
"""P0-3 路线 3：固定预算 K 下的目的表示对照（多用户图）。

三臂：显式目的 / 关闭目的通道 / 随机目的（等预算 K）。
- 固定预算：关掉峰值带（δ=10），只用 max_peak_nodes=K 截断（按 combined_score 排序）；
- τ=.30、max_hops=5、patience=99；
- K 取 15 和 30，各生成一个 judge 上下文（三臂逐题匿名打乱）。

用法：
    python -m eval.build_multiuser_budget
    python -m eval.judge_multiuser --ctx eval/outputs/band_participation/context_multiuser_budget_k15.json \
        --out eval/outputs/band_participation/judge_multiuser_budget_k15_qwen.json --model qwen3.8-flash
    python -m eval.analyze_multiuser_budget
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
OUT_TMPL = "eval/outputs/band_participation/context_multiuser_budget_k{k}.json"
SEED_K, MAX_HOPS = 5, 5
LABELS = ["系统A", "系统B", "系统C"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟）")
    ap.add_argument("--ks", default="15,30", help="预算档位，逗号分隔")
    args = ap.parse_args()
    ks = [int(x) for x in args.ks.split(",") if x.strip()]
    ids = PICK[:args.limit] if args.limit else list(PICK)

    _load_dotenv(ROOT / ".env")
    gold = yaml.safe_load(open(ROOT / GOLD, encoding="utf-8"))
    g = nx.Graph()
    for n in gold["nodes"]:
        g.add_node(n["id"])
    for e in gold["edges"]:
        g.add_edge(e["from"], e["to"], type=e["type"])
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}
    pool = sorted({p for q in qmap.values() for p in (q.get("purposes") or [])})

    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    r.peak_finder.patience = 99
    r.peak_finder.peak_tolerance = 10.0   # 关掉峰值带，预算由 K 决定
    r.purpose_filter_threshold = 0.30

    for K in ks:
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

            # 随机目的：从全局目的池抽等量短语，排除本 query 自己的目的
            rng = random.Random(f"rp:{qid}")
            cand_pool = [p for p in pool if p not in set(purposes or [])]
            rand_purposes = rng.sample(cand_pool, k=min(len(purposes or []) or 2, len(cand_pool)))

            modes = {
                "purpose_explicit": {"purpose": purposes, "purpose_blind": False},
                "purpose_blind": {"purpose": None, "purpose_blind": True},
                "purpose_random": {"purpose": rand_purposes, "purpose_blind": False},
            }
            blocks, cond_stats = {}, {}
            for name, kw in modes.items():
                # 先取 top-K id（max_peak_nodes 按 combined_score 截断），
                # 再直接 _build_path → StoryRank：绕开 select_core_nodes 补祖先，
                # 保证三臂节点数严格等于 K（池不足 K 时小于 K，分析层过滤）。
                res = r.retrieve(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                 max_peak_nodes=K, **kw)
                ids_out = [m for m, _ in (res.get("peak_memories") or [])]
                path = r._build_path(ids_out, res.get("hop_history") or [])
                out = r.inference.story_rank(str(q["text"]), path)
                story = out.get("story", "")
                user_ids = [i for i in ids_out if i[0] in "ubcde"]
                cross = (sum(1 for i in user_ids if i[0] not in aset) / len(user_ids)
                         if user_ids else None)
                blocks[name] = {"story": story, "n_nodes": len(path.get("nodes") or [])}
                cond_stats[name] = {"n_nodes": len(path.get("nodes") or []),
                                    "n_edges": len(path.get("edges") or []),
                                    "story_chars": len(story),
                                    "cross_share": None if cross is None else round(cross, 3)}
                print(f"[budget K={K}] {qid} {name} nodes={cond_stats[name]['n_nodes']} "
                      f"story={len(story)} degraded={bool(out.get('degraded'))}", flush=True)

            shuffled = list(modes)
            random.Random(f"{K}:{qid}").shuffle(shuffled)
            label_map = {name: LABELS[i] for i, name in enumerate(shuffled)}
            out_queries.append({"query_id": qid, "category": q.get("category", ""),
                                "query": q["text"], "declared_user": declared,
                                "intent_mode": q.get("intent_mode", "explicit"),
                                "allowed_subjects": allowed,
                                "systems": {label_map[n]: blocks[n] for n in modes},
                                "label_map": label_map, "cond_stats": cond_stats,
                                "random_purposes": rand_purposes})

        p = ROOT / OUT_TMPL.format(k=K)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"meta": {"experiment": "multiuser_fixed_budget", "K": K,
                                          "n": len(out_queries), "delta": 10.0,
                                          "max_hops": MAX_HOPS,
                                          "note": "三臂逐题匿名打乱；预算=top-K by combined_score"},
                                 "queries": out_queries}, ensure_ascii=False, indent=2),
                     encoding="utf-8")
        print(f"[budget] K={K} 已写 {p}（{len(out_queries)} 条）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
