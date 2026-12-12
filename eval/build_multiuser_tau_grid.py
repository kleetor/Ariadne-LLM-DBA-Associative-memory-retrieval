# -*- coding: utf-8 -*-
"""多用户图上的 δ × τ 联合网格（P0-3 第一轮，节点级，不跑 judge）。

沿用 P0-1 第一轮方法（eval/band_tau_grid.py）：
- δ（峰值容忍带）轮级阀门；τ（目的余弦阈值）节点级阀门；两者耦合。
- 4τ × 4δ × 44 条 PICK，节点层面记录：N_out / N_union / gold recall /
  跨主体占比（描述量，无正负性）/ band_ratio / 保留轮数。
- purposes 直接取自 multiuser_queries.yaml（全部 100 条都有），不触发内部推断。

用法：
    python -m eval.build_multiuser_tau_grid --limit 2        # 冒烟
    python -m eval.build_multiuser_tau_grid                  # 全量
"""

from __future__ import annotations

import argparse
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
OUT = "eval/outputs/band_participation/multiuser_tau_grid.json"
SEED_K = 5
MAX_HOPS = 5
TAUS = [0.0, 0.30, 0.45, 0.55]
DELTAS = [0.0, 0.02, 0.05, 0.10]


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
    ap = argparse.ArgumentParser(description="多用户 δ×τ 节点级网格")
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
    qs = [qmap[i] for i in ids]
    scope = {q["id"]: set(allowed_for(q, g)) for q in qs}
    print(f"[grid] queries={len(qs)} τ={TAUS} δ={DELTAS} "
          f"purposes 命中 {sum(1 for q in qs if q.get('purposes'))}/{len(qs)}", flush=True)

    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    r.peak_finder.patience = 99
    r.peak_tolerance_ratio = 0.0

    cells = []
    for tau in TAUS:
        for delta in DELTAS:
            r.purpose_filter_threshold = tau
            r.peak_finder.peak_tolerance = delta
            rows = []
            for q in qs:
                res = r.retrieve(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                 purpose=list(q.get("purposes") or []) or None)
                out_ids = _uniq([m for m, _ in (res.get("peak_memories") or [])])
                hop = res.get("hop_history") or []
                union_ids = _uniq([c.get("id") for h in hop for c in (h.get("candidates") or [])])
                gold_exp = set(q.get("gold_expected") or [])
                recall = (len(set(out_ids) & gold_exp) / len(gold_exp)) if gold_exp else None
                user_ids = [i for i in out_ids if i[0] in "ubcde"]
                allow = scope[q["id"]]
                cross = (sum(1 for i in user_ids if i[0] not in allow) / len(user_ids)
                         if user_ids else None)
                band = res.get("peak_band") or {}
                rows.append({"qid": q["id"], "n_out": len(out_ids), "n_union": len(union_ids),
                             "recall": recall, "cross_share": cross,
                             "band_ratio": float(band.get("band_ratio", 0.0)),
                             "rounds_in_band": int(band.get("rounds_in_band", 0))})

            def avg(key):
                vals = [x[key] for x in rows if x[key] is not None]
                return round(statistics.mean(vals), 3) if vals else None

            cell = {"tau": tau, "delta": delta,
                    "n_out": avg("n_out"), "n_union": avg("n_union"),
                    "recall": avg("recall"), "cross_share": avg("cross_share"),
                    "band_ratio": avg("band_ratio"), "rounds_in_band": avg("rounds_in_band")}
            cells.append(cell)
            print(f"  τ={tau:.2f} δ={delta:.2f} | N={cell['n_out']:>6} "
                  f"recall={cell['recall']} cross={cell['cross_share']} "
                  f"band={cell['band_ratio']} rounds={cell['rounds_in_band']}", flush=True)

    def grid(key, fmt, title):
        print(f"\n{title}（行=τ，列=δ）")
        corner = "τ\\δ"
        print(f"{corner:<8}" + "".join(f"{d:>10}" for d in DELTAS))
        for tau in TAUS:
            line = f"{tau:<8.2f}"
            for delta in DELTAS:
                c = next(x for x in cells if x["tau"] == tau and x["delta"] == delta)
                v = c[key]
                line += f"{fmt.format(v) if v is not None else 'n/a':>10}"
            print(line)

    grid("n_out", "{:.1f}", "N_out 均值")
    grid("recall", "{:.3f}", "gold recall 均值")
    grid("cross_share", "{:.3f}", "跨主体占比均值（描述量）")
    grid("band_ratio", "{:.2f}", "band_ratio 均值")
    grid("rounds_in_band", "{:.2f}", "保留轮数均值")

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"n": len(qs), "taus": TAUS, "deltas": DELTAS,
                                      "max_hops": MAX_HOPS, "seed_k": SEED_K,
                                      "queries": ids},
                             "cells": cells}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[grid] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
