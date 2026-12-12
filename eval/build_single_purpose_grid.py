# -*- coding: utf-8 -*-
"""τ 相对化的跨图检查：单用户图上同配置的通过率与输出量。

对照：abs τ=.30 / abs τ=.45 / pct50 / pct70，δ=10，70 条非弃权查询。
目的：看同一相对配置在单/多用户图上是否给出相近的过滤强度（可移植性证据）。

用法：python -m eval.build_single_purpose_grid
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

YAML = "data/dba_eval/comprehensive_gold.yaml"
QUERIES = "data/dba_eval/comprehensive_queries.yaml"
OUT = "eval/outputs/band_participation/single_purpose_grid.json"
CONFIGS = [
    ("abs0.30", 0.0, 0.0, 0.30),
    ("abs0.45", 0.0, 0.0, 0.45),
    ("pct50", 50.0, 0.0, 0.30),
    ("pct70", 70.0, 0.0, 0.30),
]


def _uniq(seq):
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def main() -> int:
    _load_dotenv(ROOT / ".env")
    qs = [q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]
          if q.get("category") != "abstention"]
    _, r = build_retriever(str(ROOT / YAML), vector_cache_key="comprehensive")
    r.peak_finder.patience = 99
    r.peak_finder.peak_tolerance = 10.0
    r.peak_tolerance_ratio = 0.0
    r.purpose_filter_decay = 0.0
    r.purpose_filter_min_candidates = 10

    cells = []
    for name, pct, floor, tau in CONFIGS:
        r.purpose_filter_percentile = pct
        r.purpose_filter_floor = floor
        r.purpose_filter_sigma = 0.0
        r.purpose_filter_threshold = tau
        rows = []
        for q in qs:
            res = r.retrieve(str(q["text"]), seed_k=5, max_hops=5,
                             purpose=list(q.get("purposes") or []) or None)
            ids = _uniq([m for m, _ in (res.get("peak_memories") or [])])
            gold = set(q.get("gold_expected") or [])
            recall = (len(set(ids) & gold) / len(gold)) if gold else None
            pp = res.get("purpose_pass") or []
            ins = sum(int(x.get("in", 0)) for x in pp)
            outs = sum(int(x.get("out", 0)) for x in pp)
            rows.append({"n_out": len(ids), "recall": recall,
                         "pass_rate": (outs / ins) if ins else None})
        cell = {"config": name, "percentile": pct, "threshold": tau}
        for key in ("n_out", "recall", "pass_rate"):
            vals = [x[key] for x in rows if x[key] is not None]
            cell[key] = round(statistics.mean(vals), 3) if vals else None
        cells.append(cell)
        print(f"  {name:<10} N={cell['n_out']:>6} recall={cell['recall']} "
              f"pass={cell['pass_rate']}", flush=True)

    p = ROOT / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"n": len(qs), "delta": 10.0, "graph": YAML},
                             "cells": cells}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[single-grid] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
