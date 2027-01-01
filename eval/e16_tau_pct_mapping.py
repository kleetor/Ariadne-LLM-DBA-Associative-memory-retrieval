# -*- coding: utf-8 -*-
"""E16 补充：绝对 τ 与分位点的多点对应表（节点级，无 judge）。

直接读取已归档的节点级产物，不重新检索：
- grid_node_stats.json / grid_node_stats_zh15.json：绝对 τ 细网格（42 档）汇总；
- percentile_sweep.json：分位点模式 floor=.30、min_candidates=1 的 q=5..95 汇总。

输出：
- eval/outputs/e16_fine/e16_tau_pct_mapping.json
- eval/outputs/e16_fine/e16_tau_pct_mapping.md
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
BDIR = ROOT / "eval/outputs/e16_fine"

MODELS = {
    "m3": {"grid": "grid_node_stats.json", "embedding": "BAAI/bge-m3"},
    "zh15": {"grid": "grid_node_stats_zh15.json", "embedding": "BAAI/bge-large-zh-v1.5"},
}
PCTS = list(range(5, 100, 5))
ABS_TAUS = [0.30, 0.42, 0.45, 0.466, 0.499, 0.533, 0.55, 0.60]


def load(name: str) -> Any:
    return json.loads((BDIR / name).read_text(encoding="utf-8"))


def _abs_rows(grid: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for k, v in grid["abs"].items():
        tau = float(k)
        if tau <= 0.0:
            continue
        rows.append({
            "tau": tau,
            "n_nodes": float(v["n_nodes_mean"]),
            "keep": float(v["keep_rate"]),
            "gold": float(v["gold_recall"]),
            "rounds": float(v["rounds_mean"]),
        })
    return sorted(rows, key=lambda r: r["tau"])


def _pct_rows(sweep: Dict[str, Any], mkey: str) -> List[Dict[str, Any]]:
    by_q = sweep["models"][mkey]["configs"]["floor0.30_mc1"]["by_q"]
    rows = []
    for q in PCTS:
        v = by_q[str(q)]
        rows.append({
            "q": q,
            "n_nodes": float(v["n_nodes_mean"]),
            "keep": float(v["keep_rate"]),
            "gold": float(v["gold_recall"]),
            "rounds": float(v["rounds_mean"]),
            "zero_stop": int(v["zero_stop_q"]),
        })
    return sorted(rows, key=lambda r: r["q"])


def _closest_keep(target_keep: float, target_nodes: float,
                  rows: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    best = min(rows, key=lambda r: (abs(r["keep"] - target_keep), abs(r["n_nodes"] - target_nodes)))
    return {
        key: best[key],
        "n_nodes": best["n_nodes"],
        "keep": best["keep"],
        "gold": best["gold"],
        "keep_diff": round(best["keep"] - target_keep, 4),
        "nodes_diff": round(best["n_nodes"] - target_nodes, 2),
    }


def main() -> None:
    sweep = load("percentile_sweep.json")
    out: Dict[str, Any] = {
        "meta": {
            "experiment": "E16/tau-pct-mapping",
            "note": "node-level only; abs grid vs percentile mc=1 (floor=.30); matching by keep_rate then n_nodes",
            "pct_config": "floor=0.30, min_candidates=1",
            "pcts": PCTS,
            "abs_taus": ABS_TAUS,
        },
        "models": {},
    }
    md = ["# E16 绝对 τ ↔ 分位点多点对应（节点级，无 judge）\n",
          "分位点取 `floor=.30`、`min_candidates=1`；匹配口径为先按 keep 率最近、再按节点数最近。\n"]

    for mkey, cfg in MODELS.items():
        grid = load(cfg["grid"])
        arows = _abs_rows(grid)
        prows = _pct_rows(sweep, mkey)

        # 1) 每个分位 q → 最接近的绝对 τ
        pct_to_abs = []
        for pr in prows:
            m = _closest_keep(pr["keep"], pr["n_nodes"], arows, "tau")
            pct_to_abs.append({
                "pct_q": pr["q"], "pct_nodes": pr["n_nodes"], "pct_keep": pr["keep"],
                "pct_gold": pr["gold"], "pct_rounds": pr["rounds"],
                "abs_tau": m["tau"],
                "abs_nodes": m["n_nodes"], "abs_keep": m["keep"], "abs_gold": m["gold"],
                "keep_diff": m["keep_diff"], "nodes_diff": m["nodes_diff"],
            })

        # 2) 每个选定绝对 τ → 最接近的分位 q
        abs_to_pct = []
        for tau in ABS_TAUS:
            ar = next((r for r in arows if abs(r["tau"] - tau) < 1e-9), None)
            if ar is None:
                continue
            m = _closest_keep(ar["keep"], ar["n_nodes"], prows, "q")
            abs_to_pct.append({
                "abs_tau": tau, "abs_nodes": ar["n_nodes"], "abs_keep": ar["keep"],
                "abs_gold": ar["gold"],
                "pct_q": m["q"], "pct_nodes": m["n_nodes"], "pct_keep": m["keep"],
                "pct_gold": m["gold"],
                "keep_diff": m["keep_diff"], "nodes_diff": m["nodes_diff"],
            })

        out["models"][mkey] = {
            "embedding": cfg["embedding"],
            "pct_to_abs": pct_to_abs,
            "abs_to_pct": abs_to_pct,
        }

    # 跨模型：同一分位 q 映射到的绝对 τ 是否接近
    m3 = {r["pct_q"]: r for r in out["models"]["m3"]["pct_to_abs"]}
    zh = {r["pct_q"]: r for r in out["models"]["zh15"]["pct_to_abs"]}
    cross = []
    for q in PCTS:
        a, b = m3[q], zh[q]
        cross.append({
            "pct_q": q,
            "m3_abs_tau": a["abs_tau"], "zh15_abs_tau": b["abs_tau"],
            "tau_diff_zh_minus_m3": round(b["abs_tau"] - a["abs_tau"], 3),
            "m3_keep": a["abs_keep"], "zh15_keep": b["abs_keep"],
            "keep_gap": round(abs(a["abs_keep"] - b["abs_keep"]), 4),
        })
    out["cross_model_same_q"] = cross
    out["cross_model_summary"] = {
        "mean_tau_diff_zh_minus_m3": round(st.mean(abs(x["tau_diff_zh_minus_m3"]) for x in cross), 3),
        "max_tau_diff": round(max(abs(x["tau_diff_zh_minus_m3"]) for x in cross), 3),
        "mean_keep_gap": round(st.mean(x["keep_gap"] for x in cross), 4),
    }

    (BDIR / "e16_tau_pct_mapping.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for mkey, mname in [("m3", "bge-m3"), ("zh15", "bge-large-zh-v1.5")]:
        md.append(f"\n## {mname}：分位 q → 匹配绝对 τ（mc=1）\n")
        md.append("| q | pct 节点 | pct keep | pct gold | 匹配 abs τ | abs 节点 | abs keep | abs gold | node差 |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in out["models"][mkey]["pct_to_abs"]:
            md.append(f"| {r['pct_q']} | {r['pct_nodes']:.2f} | {r['pct_keep']:.3f} | {r['pct_gold']:.3f} | "
                      f"{r['abs_tau']:.3f} | {r['abs_nodes']:.2f} | {r['abs_keep']:.3f} | {r['abs_gold']:.3f} | "
                      f"{r['nodes_diff']:+.2f} |")
        md.append(f"\n### {mname}：绝对 τ → 匹配分位 q\n")
        md.append("| abs τ | abs 节点 | abs keep | abs gold | 匹配 q | pct 节点 | pct keep | pct gold | node差 |")
        md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in out["models"][mkey]["abs_to_pct"]:
            md.append(f"| {r['abs_tau']:.3f} | {r['abs_nodes']:.2f} | {r['abs_keep']:.3f} | {r['abs_gold']:.3f} | "
                      f"q{r['pct_q']} | {r['pct_nodes']:.2f} | {r['pct_keep']:.3f} | {r['pct_gold']:.3f} | "
                      f"{r['nodes_diff']:+.2f} |")

    md.append("\n## 跨模型：同一分位 q 匹配到的绝对 τ 差\n")
    md.append("| q | m3 abs τ | zh15 abs τ | 差(zh−m3) | 匹配后 keep 差 |")
    md.append("|---:|---:|---:|---:|---:|")
    for x in cross:
        md.append(f"| {x['pct_q']} | {x['m3_abs_tau']:.3f} | {x['zh15_abs_tau']:.3f} | "
                  f"{x['tau_diff_zh_minus_m3']:+.3f} | {x['keep_gap']:.4f} |")
    md.append(f"\n- 同 q 匹配到的绝对 τ 跨模型差均值 {out['cross_model_summary']['mean_tau_diff_zh_minus_m3']:.3f}、"
              f"最大 {out['cross_model_summary']['max_tau_diff']:.3f}；"
              f"匹配后 keep 差均值 {out['cross_model_summary']['mean_keep_gap']:.4f}。")
    (BDIR / "e16_tau_pct_mapping.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote e16_tau_pct_mapping.json/.md")


if __name__ == "__main__":
    main()
