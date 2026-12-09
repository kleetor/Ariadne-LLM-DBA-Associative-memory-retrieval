# -*- coding: utf-8 -*-
"""δ × τ 联合网格：两把“减小输出”的旋钮叠加后，节点层面怎么走。

- δ（峰值容忍带）：轮级阀门，砍掉低于峰值带的整轮。
- τ（目的过滤阈值）：节点级阀门，砍掉与目的余弦低于 τ 的节点。

两者耦合：τ 改变每轮候选集 → 改变轮均分 μ → 改变寻峰/带宽。所以必须联合看。

只看节点，不跑 judge。每个格子记录：
    N_out（输出节点）、N_union（候选并集）、gold recall（命中 gold_expected 比例）、
    purpose-cos 均值（输出节点与目的向量的余弦，相关性代理）、
    off-scene（输出节点中不在 gold 场景内的比例，漂移代理）、band_ratio。

用法：
    python -m eval.band_tau_grid --limit 5      # 冒烟
    python -m eval.band_tau_grid                # 全量 3τ × 4δ × 70
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

SEED_K = 5
MAX_HOPS = 5
TAUS = [0.30, 0.45, 0.55]
DELTAS = [0.0, 0.02, 0.05, 0.10]


def _uniq(seq):
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _load_purposes(path: str) -> Dict[str, List[str]]:
    if not path:
        return {}
    p = ROOT / path
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for row in data.get("queries", []):
        raw = (row.get("stats") or {}).get("purposes")
        if isinstance(raw, str):
            try:
                raw = ast.literal_eval(raw)
            except Exception:
                raw = None
        if raw:
            out[row["query_id"]] = [str(x) for x in raw]
    return out


def _scene(nid: str) -> str:
    return nid[1] if len(nid) >= 2 else "?"


def _cos(pv: np.ndarray, nv: np.ndarray) -> float:
    a = pv / (np.linalg.norm(pv) + 1e-8)
    b = nv / (np.linalg.norm(nv) + 1e-8)
    return float(np.dot(a, b))


def main() -> int:
    ap = argparse.ArgumentParser(description="δ × τ 联合节点诊断")
    ap.add_argument("--yaml", default="data/dba_eval/comprehensive_gold.yaml")
    ap.add_argument("--queries", default="data/dba_eval/comprehensive_queries.yaml")
    ap.add_argument("--cache-key", default="comprehensive")
    ap.add_argument("--purposes-from", default="eval/outputs/e3/context_e3_current_20261201.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="eval/outputs/band_participation/delta_tau_grid.json")
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    with open(ROOT / args.queries, encoding="utf-8") as f:
        qs = [q for q in (yaml.safe_load(f) or {}).get("queries", [])
              if str(q.get("category") or "") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]
    pmap = _load_purposes(args.purposes_from)
    print(f"[grid] queries={len(qs)} τ={TAUS} δ={DELTAS} "
          f"purposes命中 {sum(1 for q in qs if q['id'] in pmap)}/{len(qs)}", flush=True)

    _, r = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.cache_key)
    vecs = r.vector_store._content_vectors
    # 目的向量按 query 预计算一次（跨 τ/δ 复用）
    pv_by_qid = {}
    for q in qs:
        ps = pmap.get(q["id"]) or list(q.get("purposes") or [])
        if ps:
            pv_by_qid[q["id"]] = r.purpose_model.get_purpose_vector(ps)
    print(f"[grid] 目的向量预计算 {len(pv_by_qid)} 条", flush=True)

    cells = []
    for tau in TAUS:
        for delta in DELTAS:
            r.purpose_filter_threshold = tau
            r.peak_finder.peak_tolerance = delta
            r.peak_tolerance_ratio = 0.0
            rows = []
            for q in qs:
                ps = pmap.get(q["id"]) or list(q.get("purposes") or []) or None
                res = r.retrieve(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS, purpose=ps)
                out_ids = _uniq([m for m, _ in (res.get("peak_memories") or [])])
                hop = res.get("hop_history") or []
                union_ids = _uniq([c.get("id") for h in hop for c in (h.get("candidates") or [])])
                gold = set(q.get("gold_expected") or [])
                recall = (len(set(out_ids) & gold) / len(gold)) if gold else None
                gold_scenes = {_scene(g) for g in gold}
                off = (sum(1 for i in out_ids if _scene(i) not in gold_scenes) / len(out_ids)
                       if (gold_scenes and out_ids) else None)
                pv = pv_by_qid.get(q["id"])
                coss = []
                if pv is not None:
                    for nid in out_ids:
                        nv = vecs.get(nid)
                        if nv is not None:
                            coss.append(_cos(pv, nv))
                band = res.get("peak_band") or {}
                rows.append({"qid": q["id"], "n_out": len(out_ids), "n_union": len(union_ids),
                             "recall": recall, "purpose_cos": (statistics.mean(coss) if coss else None),
                             "off_scene": off, "band_ratio": float(band.get("band_ratio", 0.0)),
                             "rounds_in_band": int(band.get("rounds_in_band", 0))})
            def avg(key):
                vals = [x[key] for x in rows if x[key] is not None]
                return round(statistics.mean(vals), 3) if vals else None
            cell = {"tau": tau, "delta": delta,
                    "n_out": avg("n_out"), "n_union": avg("n_union"),
                    "recall": avg("recall"), "purpose_cos": avg("purpose_cos"),
                    "off_scene": avg("off_scene"), "band_ratio": avg("band_ratio"),
                    "rounds_in_band": avg("rounds_in_band")}
            cells.append(cell)
            print(f"  τ={tau:.2f} δ={delta:.2f} | N={cell['n_out']:>6} "
                  f"recall={cell['recall']} cos={cell['purpose_cos']} "
                  f"off={cell['off_scene']} band={cell['band_ratio']}", flush=True)

    # 打印四张网格
    def grid(key, fmt="{:.2f}", title=""):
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
    grid("purpose_cos", "{:.3f}", "purpose-cos 均值")
    grid("off_scene", "{:.3f}", "off-scene 比例均值")
    grid("band_ratio", "{:.2f}", "band_ratio 均值")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {"n": len(qs), "taus": TAUS, "deltas": DELTAS,
                                        "purposes_from": args.purposes_from},
                               "cells": cells}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[grid] 已写: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
