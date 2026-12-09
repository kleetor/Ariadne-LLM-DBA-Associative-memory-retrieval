# -*- coding: utf-8 -*-
"""峰值带 δ 诊断（只看节点，不跑 judge）。

问题：P0-1 要先回答“峰值带到底能不能切”。当前 δ=0.10 绝对带宽约为轮均分极差的 2 倍，
所有扩展轮进带，输出≈全轮并集。本脚本在 comprehensive 图 + 70 条非弃权查询上扫：

- 绝对 δ：0 / 0.02 / 0.05 / 0.10
- 相对 δ：ratio × (peak_mean − min 轮均分)，ratio = 0.1 / 0.3 / 0.5

每个格子记录：输出节点数、全轮并集、仅峰值轮、band_ratio、进带轮数、轮均分极差，
以及“输出==全轮并集”“band_ratio==1.0”的题数。另打印指定 query 的逐跳 μ 与阈值。

用法：
    python -m eval.band_participation
    python -m eval.band_participation --show-qid q19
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

SEED_K = 5
MAX_HOPS = 5


def _uniq(seq):
    out, seen = [], set()
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _stats(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _load_purposes(path: str) -> Dict[str, List[str]]:
    """从 E3 上下文 stats 里读回当时的 purposes（inferred），保证与论文批次一致。"""
    if not path:
        return {}
    p = ROOT / path
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: Dict[str, List[str]] = {}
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


def run_config(r, qs, purpose_map, tol=None, ratio=0.0, show_qid=None):
    if tol is not None:
        r.peak_finder.peak_tolerance = float(tol)
        r.peak_tolerance_ratio = 0.0
    else:
        r.peak_tolerance_ratio = float(ratio)

    rows: List[Dict[str, Any]] = []
    for q in qs:
        purposes = purpose_map.get(q["id"]) or list(q.get("purposes") or []) or None
        res = r.retrieve(
            str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
            purpose=purposes,
        )
        hop = res.get("hop_history") or []
        out_ids = _uniq([m for m, _ in (res.get("peak_memories") or [])])
        union_ids = _uniq([c.get("id") for h in hop for c in (h.get("candidates") or [])])
        means = [float(h.get("mean_score", 0)) for h in hop[1:]]
        peak_mean = max(means) if means else None
        peak_ids = _uniq(
            [c.get("id") for h in hop[1:]
             for c in (h.get("candidates") or [])
             if peak_mean is not None and abs(float(h.get("mean_score", 0)) - peak_mean) < 1e-9]
        )
        seed_ids = _uniq([c.get("id") for c in (hop[0].get("candidates") or [])]) if hop else []
        band = res.get("peak_band") or {}
        rows.append({
            "qid": q["id"],
            "n_out": len(out_ids),
            "n_union": len(union_ids),
            "n_peak_only": len(_uniq(seed_ids + peak_ids)),
            "band_ratio": float(band.get("band_ratio", 0.0)),
            "rounds_total": int(band.get("rounds_total", 0)),
            "rounds_in_band": int(band.get("rounds_in_band", 0)),
            "delta": float(band.get("delta", 0.0)),
            "peak_mean": peak_mean,
            "hop_spread": (max(means) - min(means)) if means else 0.0,
            "hop_means": [round(m, 4) for m in means],
        })
        if show_qid and q["id"] == show_qid:
            print(f"    [{q['id']}] hop_means={rows[-1]['hop_means']} peak={peak_mean:.4f} "
                  f"delta={rows[-1]['delta']:.4f} threshold={(peak_mean - rows[-1]['delta']):.4f} "
                  f"in_band={rows[-1]['rounds_in_band']}/{rows[-1]['rounds_total']} "
                  f"n_out={rows[-1]['n_out']} n_union={rows[-1]['n_union']}")

    n_out = [x["n_out"] for x in rows]
    return {
        "tol": tol, "ratio": ratio,
        "n_out": _stats(n_out),
        "n_union": _stats([x["n_union"] for x in rows]),
        "n_peak_only": _stats([x["n_peak_only"] for x in rows]),
        "band_ratio": _stats([x["band_ratio"] for x in rows]),
        "rounds_in_band": _stats([x["rounds_in_band"] for x in rows]),
        "hop_spread": _stats([x["hop_spread"] for x in rows]),
        "n_out_eq_union": sum(1 for x in rows if x["n_out"] == x["n_union"]),
        "band_ratio_eq_1": sum(1 for x in rows if abs(x["band_ratio"] - 1.0) < 1e-9),
        "n_queries": len(rows),
        "per_query": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="峰值带 δ 诊断（只看节点）")
    ap.add_argument("--yaml", default="data/dba_eval/comprehensive_gold.yaml")
    ap.add_argument("--queries", default="data/dba_eval/comprehensive_queries.yaml")
    ap.add_argument("--cache-key", default="comprehensive")
    ap.add_argument("--purposes-from", default="eval/outputs/e3/context_e3_current_20261201.json",
                    help="从 E3 上下文 stats 读回当时的 inferred purposes；为空则用 queries.yaml")
    ap.add_argument("--show-qid", default="q19")
    ap.add_argument("--out", default="eval/outputs/band_participation/delta_sweep.json")
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    with open(ROOT / args.queries, encoding="utf-8") as f:
        qs = [q for q in (yaml.safe_load(f) or {}).get("queries", [])
              if str(q.get("category") or "") != "abstention"]
    print(f"[band] queries={len(qs)} seed_k={SEED_K} max_hops={MAX_HOPS} "
          f"emb={os.environ.get('EMBEDDING_MODEL')}", flush=True)

    _, r = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.cache_key)
    purpose_map = _load_purposes(args.purposes_from)
    print(f"[band] purposes_from={args.purposes_from} "
          f"命中 {len(purpose_map)}/{len(qs)} 条", flush=True)

    configs = [("绝对", t, None) for t in (0.0, 0.02, 0.05, 0.10)]
    configs += [("相对", None, rt) for rt in (0.1, 0.3, 0.5)]

    results = []
    print(f"\n{'模式':<6}{'δ/ratio':>9}  {'N均值':>7}{'N中位':>7}  {'并集':>6}  {'仅峰':>6}  "
          f"{'带比':>6}  {'进带轮':>6}  {'输出=并集':>9}  {'带比=1':>7}  {'μ极差':>7}")
    for mode, tol, ratio in configs:
        if args.show_qid:
            print(f"  -- {mode} δ={tol} ratio={ratio} --")
        cfg = run_config(r, qs, purpose_map, tol=tol, ratio=ratio, show_qid=args.show_qid)
        cfg["mode"] = mode
        cfg["label"] = f"δ={tol}" if tol is not None else f"ratio={ratio}"
        results.append(cfg)
        print(f"{mode:<6}{(cfg['label']):>9}  {cfg['n_out']['mean']:>7.1f}{cfg['n_out']['median']:>7.1f}  "
              f"{cfg['n_union']['mean']:>6.1f}  {cfg['n_peak_only']['mean']:>6.1f}  "
              f"{cfg['band_ratio']['mean']:>6.3f}  {cfg['rounds_in_band']['mean']:>6.2f}  "
              f"{cfg['n_out_eq_union']:>4}/{cfg['n_queries']:<4}  "
              f"{cfg['band_ratio_eq_1']:>3}/{cfg['n_queries']:<3}  "
              f"{cfg['hop_spread']['mean']:>7.4f}", flush=True)

    payload = {
        "meta": {
            "yaml": args.yaml, "queries": args.queries, "seed_k": SEED_K,
            "max_hops": MAX_HOPS, "n_queries": len(qs),
            "embedding": os.environ.get("EMBEDDING_MODEL"),
            "purposes_from": args.purposes_from or "queries.yaml",
            "purpose": "injected（E3 上下文 stats 读回优先，缺失回退 queries.yaml）",
            "note": "只看节点；无 judge。band_ratio = 输出(含种子)/全部候选。",
        },
        "configs": [{k: v for k, v in c.items() if k != "per_query"} for c in results],
        "per_query": {c["label"]: c["per_query"] for c in results},
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[band] 已写: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
