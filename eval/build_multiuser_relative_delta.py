# -*- coding: utf-8 -*-
"""收尾：多用户图上的相对 δ（尺度无关）vs 绝对 δ 节点级对照。

相对模式已实现：δ_eff = ratio × (peak_mean − min(hop_means))（core/peak_find.py）。
固定 τ=.30、max_hops=5、patience=99；44 条 PICK。

用法：python -m eval.build_multiuser_relative_delta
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
OUT = "eval/outputs/band_participation/multiuser_relative_delta.json"
RATIOS = [0.1, 0.2, 0.3, 0.5]
ABSOLUTES = [0.02, 0.05, 0.10]
TAU = 0.30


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
    r.purpose_filter_threshold = TAU

    configs = [(f"abs{delta:.2f}", 0.0, delta) for delta in ABSOLUTES] + \
              [(f"ratio{ratio:.1f}", ratio, 0.0) for ratio in RATIOS]
    cells = []
    for name, ratio, delta in configs:
        r.peak_tolerance_ratio = ratio
        r.peak_finder.peak_tolerance = delta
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
            band = res.get("peak_band") or {}
            rows.append({"n_out": len(ids), "recall": recall, "cross_share": cross,
                         "band_ratio": float(band.get("band_ratio", 0.0)),
                         "rounds_in_band": int(band.get("rounds_in_band", 0))})
        cell = {"config": name, "ratio": ratio, "delta": delta}
        for key in ("n_out", "recall", "cross_share", "band_ratio", "rounds_in_band"):
            vals = [x[key] for x in rows if x[key] is not None]
            cell[key] = round(statistics.mean(vals), 3) if vals else None
        cells.append(cell)
        print(f"  {name:<10} N={cell['n_out']:>6} recall={cell['recall']} "
              f"band={cell['band_ratio']} rounds={cell['rounds_in_band']} "
              f"cross={cell['cross_share']}", flush=True)

    p = ROOT / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"n": len(qs), "tau": TAU, "ratios": RATIOS,
                                      "absolutes": ABSOLUTES},
                             "cells": cells}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[rel] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
