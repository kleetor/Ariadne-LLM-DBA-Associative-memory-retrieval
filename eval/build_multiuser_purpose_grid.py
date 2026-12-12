# -*- coding: utf-8 -*-
"""τ 相对化第一轮：绝对 τ vs μ+kσ vs 分位点（多用户图，节点级）。

固定 δ=10（关掉峰值带）、max_hops=5、patience=99，44 条 PICK，purposes 注入。
目标：找到能与绝对 τ=.30 对齐输出量的相对配置（N≈58、recall≈.96），
并观察每跳目的过滤通过率（purpose_pass）的差异。

用法：python -m eval.build_multiuser_purpose_grid
"""

from __future__ import annotations

import json
import os
import statistics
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
OUT = "eval/outputs/band_participation/multiuser_purpose_grid.json"

# (name, percentile, floor, sigma, threshold)
CONFIGS = [
    ("abs0.30", 0.0, 0.0, 0.0, 0.30),
    ("abs0.40", 0.0, 0.0, 0.0, 0.40),
    ("abs0.45", 0.0, 0.0, 0.0, 0.45),
    ("sigma0.5", 0.0, 0.0, 0.5, 0.30),
    ("sigma1.0", 0.0, 0.0, 1.0, 0.30),
    ("pct30", 30.0, 0.0, 0.0, 0.30),
    ("pct50", 50.0, 0.0, 0.0, 0.30),
    ("pct70", 70.0, 0.0, 0.0, 0.30),
    ("pct50_floor30", 50.0, 0.30, 0.0, 0.30),
]


def _uniq(seq):
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def allowed_for(q, g):
    gold_ids = list(q.get("gold_expected") or [])
    if q.get("intent_mode") == "follow_up":
        return list(q.get("topic_participants") or ["u"])
    if q.get("b_class"):
        return ["e"]
    declared = gold_ids[0][0] if gold_ids else "u"
    return ego_scope(g, declared)


def main() -> int:
    _load_dotenv(ROOT / ".env")
    gold = yaml.safe_load(open(ROOT / GOLD, encoding="utf-8"))
    g = nx.Graph()
    for n in gold["nodes"]:
        g.add_node(n["id"])
    for e in gold["edges"]:
        g.add_edge(e["from"], e["to"], type=e["type"])
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}
    qs = [qmap[i] for i in PICK]
    scope = {q["id"]: set(allowed_for(q, g)) for q in qs}

    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    r.peak_finder.patience = 99
    r.peak_finder.peak_tolerance = 10.0
    r.peak_tolerance_ratio = 0.0
    r.purpose_filter_decay = 0.0
    r.purpose_filter_min_candidates = 10

    cells = []
    for name, pct, floor, sigma, tau in CONFIGS:
        r.purpose_filter_percentile = pct
        r.purpose_filter_floor = floor
        r.purpose_filter_sigma = sigma
        r.purpose_filter_threshold = tau
        rows = []
        for q in qs:
            res = r.retrieve(str(q["text"]), seed_k=5, max_hops=5,
                             purpose=list(q.get("purposes") or []) or None)
            ids = _uniq([m for m, _ in (res.get("peak_memories") or [])])
            gold_exp = set(q.get("gold_expected") or [])
            recall = (len(set(ids) & gold_exp) / len(gold_exp)) if gold_exp else None
            user_ids = [i for i in ids if i[0] in "ubcde"]
            cross = (sum(1 for i in user_ids if i[0] not in scope[q["id"]]) / len(user_ids)
                     if user_ids else None)
            pp = res.get("purpose_pass") or []
            ins = sum(int(x.get("in", 0)) for x in pp)
            outs = sum(int(x.get("out", 0)) for x in pp)
            rows.append({"n_out": len(ids), "recall": recall, "cross_share": cross,
                         "pass_rate": (outs / ins) if ins else None})
        cell = {"config": name, "percentile": pct, "floor": floor,
                "sigma": sigma, "threshold": tau}
        for key in ("n_out", "recall", "cross_share", "pass_rate"):
            vals = [x[key] for x in rows if x[key] is not None]
            cell[key] = round(statistics.mean(vals), 3) if vals else None
        cells.append(cell)
        print(f"  {name:<14} N={cell['n_out']:>6} recall={cell['recall']} "
              f"pass={cell['pass_rate']} cross={cell['cross_share']}", flush=True)

    p = ROOT / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"n": len(qs), "delta": 10.0, "max_hops": 5},
                             "cells": cells}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[tau-grid] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
