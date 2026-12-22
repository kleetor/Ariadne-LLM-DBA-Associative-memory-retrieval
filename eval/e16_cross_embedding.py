# -*- coding: utf-8 -*-
"""E16 证明点 A/B：bge-m3 vs bge-large-zh-v1.5 跨模型节点级对照。

输入（均已生成）：
- eval/outputs/e16_fine/grid_node_stats.json        （m3 细网格）
- eval/outputs/e16_fine/grid_node_stats_zh15.json   （zh15 细网格）
- eval/.cache/comprehensive_vectors.pkl / comprehensive_zh15_vectors.pkl
- eval/outputs/e16_fine/_query_cache.pkl / _query_cache_zh15.pkl（逐题目的向量）

输出：
- eval/outputs/e16_fine/cross_embedding.json
- eval/outputs/e16_fine/cross_embedding.md
"""

from __future__ import annotations

import json
import math
import pickle
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

M3_GRID = "eval/outputs/e16_fine/grid_node_stats.json"
ZH_GRID = "eval/outputs/e16_fine/grid_node_stats_zh15.json"
M3_VEC = "eval/.cache/comprehensive_vectors.pkl"
ZH_VEC = "eval/.cache/comprehensive_zh15_vectors.pkl"
M3_QC = "eval/outputs/e16_fine/_query_cache.pkl"
ZH_QC = "eval/outputs/e16_fine/_query_cache_zh15.pkl"
QUERIES = "data/dba_eval/comprehensive_queries.yaml"
OUT_JSON = "eval/outputs/e16_fine/cross_embedding.json"
OUT_MD = "eval/outputs/e16_fine/cross_embedding.md"

SEL_TAUS = [0.0, 0.30, 0.33, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
SEL_PCTS = ["25", "50", "75", "95"]
KEEP_TARGETS = [0.90, 0.75, 0.50, 0.25, 0.10]


def load_json(p):
    return json.load(open(ROOT / p, encoding="utf-8"))


def load_pkl(p):
    return pickle.loads((ROOT / p).read_bytes())


def cosine_stats(qc_pkl: str, vec_pkl: str):
    qc = load_pkl(qc_pkl)
    vecs = load_pkl(vec_pkl)
    ids = sorted(vecs.keys())
    M = np.array([vecs[i] for i in ids], dtype=float)
    M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
    with open(ROOT / QUERIES, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    per_q = []
    all_cos = []
    for q in qs:
        qid = str(q["id"])
        pv = np.asarray(qc[qid]["pvec"], dtype=float)
        pv = pv / (np.linalg.norm(pv) + 1e-8)
        cos = M @ pv
        all_cos.append(cos)
        per_q.append({
            "qid": qid,
            "min": float(cos.min()), "max": float(cos.max()),
            "p10": float(np.percentile(cos, 10)), "p25": float(np.percentile(cos, 25)),
            "p50": float(np.percentile(cos, 50)), "p75": float(np.percentile(cos, 75)),
            "p90": float(np.percentile(cos, 90)),
            "mean": float(cos.mean()), "std": float(cos.std()),
            "range": float(cos.max() - cos.min()),
            "iqr": float(np.percentile(cos, 75) - np.percentile(cos, 25)),
            "below_030": float((cos < 0.30).mean()),
            "below_035": float((cos < 0.35).mean()),
            "below_040": float((cos < 0.40).mean()),
            "below_045": float((cos < 0.45).mean()),
        })
    pooled = np.concatenate(all_cos)
    agg = {}
    for key in ["min", "max", "p10", "p25", "p50", "p75", "p90", "mean", "std", "range", "iqr",
                "below_030", "below_035", "below_040", "below_045"]:
        agg[key] = round(st.mean(x[key] for x in per_q), 4)
    agg["pooled"] = {
        "min": round(float(pooled.min()), 4),
        "p10": round(float(np.percentile(pooled, 10)), 4),
        "p25": round(float(np.percentile(pooled, 25)), 4),
        "p50": round(float(np.percentile(pooled, 50)), 4),
        "p75": round(float(np.percentile(pooled, 75)), 4),
        "p90": round(float(np.percentile(pooled, 90)), 4),
        "max": round(float(pooled.max()), 4),
        "n_pairs": int(pooled.size),
    }
    agg["n_queries"] = len(qs)
    agg["n_nodes"] = len(ids)
    agg["n_queries_min_below_030"] = int(sum(1 for x in per_q if x["min"] < 0.30))
    agg["n_queries_min_below_035"] = int(sum(1 for x in per_q if x["min"] < 0.35))
    agg["n_queries_min_below_040"] = int(sum(1 for x in per_q if x["min"] < 0.40))
    return agg, per_q


def row(grid, mode, level):
    return grid[mode][str(level)]


def main():
    g3 = load_json(M3_GRID)
    gz = load_json(ZH_GRID)
    dist3, perq3 = cosine_stats(M3_QC, M3_VEC)
    distz, perqz = cosine_stats(ZH_QC, ZH_VEC)

    # absolute table
    abs_rows = []
    for t in SEL_TAUS:
        key = str(t) if t != 0 else "0.0"
        if key not in g3["abs"]:
            key = str(float(t))
        r3 = g3["abs"][key]
        rz = gz["abs"][key]
        abs_rows.append({
            "tau": t,
            "m3_nodes": r3["n_nodes_mean"], "zh_nodes": rz["n_nodes_mean"],
            "m3_keep": r3["keep_rate"], "zh_keep": rz["keep_rate"],
            "m3_changed": r3["changed_q_vs_base"], "zh_changed": rz["changed_q_vs_base"],
            "m3_gold": r3["gold_recall"], "zh_gold": rz["gold_recall"],
            "m3_rounds": r3["rounds_mean"], "zh_rounds": rz["rounds_mean"],
        })

    # onset / steepness
    def effective_onset(grid, mode="abs"):
        for lv, r in sorted(grid[mode].items(), key=lambda kv: float(kv[0])):
            if float(lv) == 0.0:
                continue
            if r.get("changed_q_vs_base", 0) > 0 or r.get("keep_rate", 1.0) < 0.999:
                return float(lv), r
        return None, None

    def target_tau(grid, target_keep):
        """第一个 keep <= target 的绝对 τ（网格 step 0.01）。"""
        for lv, r in sorted(grid["abs"].items(), key=lambda kv: float(kv[0])):
            t = float(lv)
            if t == 0.0:
                continue
            if r["keep_rate"] <= target_keep:
                return t, r["keep_rate"], r["n_nodes_mean"]
        return None, None, None

    onset3, on3row = effective_onset(g3)
    onsetz, onzrow = effective_onset(gz)
    matched = []
    for tk in KEEP_TARGETS:
        t3, k3, n3 = target_tau(g3, tk)
        tz, kz, nz = target_tau(gz, tk)
        matched.append({
            "target_keep": tk,
            "m3_tau": t3, "zh_tau": tz,
            "tau_diff_zh_minus_m3": (round(tz - t3, 3) if (t3 is not None and tz is not None) else None),
            "m3_actual_keep": k3, "zh_actual_keep": kz,
            "m3_nodes": n3, "zh_nodes": nz,
        })

    # percentile table
    pct_rows = []
    for q in SEL_PCTS:
        r3 = g3["pct"][q]
        rz = gz["pct"][q]
        pct_rows.append({
            "q": q,
            "m3_nodes": r3["n_nodes_mean"], "zh_nodes": rz["n_nodes_mean"],
            "m3_keep": r3["keep_rate"], "zh_keep": rz["keep_rate"],
            "m3_changed": r3["changed_q_vs_base"], "zh_changed": rz["changed_q_vs_base"],
            "m3_gold": r3["gold_recall"], "zh_gold": rz["gold_recall"],
        })

    # summary quantile vs absolute cross-model gap
    all_q = sorted(g3["pct"].keys(), key=float)
    keep_gap_pct = [abs(g3["pct"][q]["keep_rate"] - gz["pct"][q]["keep_rate"]) for q in all_q]
    nodes_gap_pct = [abs(g3["pct"][q]["n_nodes_mean"] - gz["pct"][q]["n_nodes_mean"]) for q in all_q]
    gold_gap_pct = [abs(g3["pct"][q]["gold_recall"] - gz["pct"][q]["gold_recall"]) for q in all_q]
    # absolute at shared grid points 0.30..0.60
    shared_t = [t for t in sorted(set(float(x) for x in g3["abs"].keys()) & set(float(x) for x in gz["abs"].keys()))
                if t >= 0.30]
    keep_gap_abs = [abs(g3["abs"][str(t)]["keep_rate"] - gz["abs"][str(t)]["keep_rate"]) for t in shared_t]
    nodes_gap_abs = [abs(g3["abs"][str(t)]["n_nodes_mean"] - gz["abs"][str(t)]["n_nodes_mean"]) for t in shared_t]

    data = {
        "meta": {"experiment": "E16/cross-embedding-node", "judge": None,
                 "models": ["BAAI/bge-m3", "BAAI/bge-large-zh-v1.5"]},
        "cosine_distribution": {"m3": dist3, "zh15": distz},
        "absolute": {
            "selected": abs_rows,
            "onset": {"m3": onset3, "zh15": onsetz},
            "keep_matched_tau": matched,
        },
        "percentile": {"selected": pct_rows},
        "summary": {
            "abs_same_tau_keep_gap_mean": round(st.mean(keep_gap_abs), 4),
            "abs_same_tau_keep_gap_max": round(max(keep_gap_abs), 4),
            "abs_same_tau_nodes_gap_mean": round(st.mean(nodes_gap_abs), 2),
            "abs_same_tau_nodes_gap_max": round(max(nodes_gap_abs), 2),
            "pct_same_q_keep_gap_mean": round(st.mean(keep_gap_pct), 4),
            "pct_same_q_keep_gap_max": round(max(keep_gap_pct), 4),
            "pct_same_q_nodes_gap_mean": round(st.mean(nodes_gap_pct), 2),
            "pct_same_q_nodes_gap_max": round(max(nodes_gap_pct), 2),
            "pct_same_q_gold_gap_mean": round(st.mean(gold_gap_pct), 4),
            "pct_same_q_gold_gap_max": round(max(gold_gap_pct), 4),
        },
    }
    out_path = ROOT / OUT_JSON
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    md = []
    md.append("# E16 跨模型节点级对照：bge-m3 vs bge-large-zh-v1.5\n")
    md.append("## 1. purpose–node 余弦分布（70 题 × 163 节点）\n")
    md.append("| 指标 | bge-m3 | bge-large-zh-v1.5 | 差(zh15−m3) |")
    md.append("|---|---:|---:|---:|")
    for key in ["min", "p10", "p25", "p50", "p75", "p90", "max", "mean", "std", "range", "iqr",
                "below_030", "below_035", "below_040", "below_045"]:
        a, b = dist3[key], distz[key]
        md.append(f"| {key} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
    md.append(f"\n- 至少有 1 个节点余弦 <0.30 的题数：m3 {dist3['n_queries_min_below_030']}/70，"
              f"zh15 {distz['n_queries_min_below_030']}/70")
    md.append(f"- 至少有 1 个节点余弦 <0.35 的题数：m3 {dist3['n_queries_min_below_035']}/70，"
              f"zh15 {distz['n_queries_min_below_035']}/70\n")

    md.append("## 2. 绝对 τ（同一 τ 在两模型上不可比）\n")
    md.append("| τ | m3 节点 | zh15 节点 | m3 keep | zh15 keep | m3 变化题 | zh15 变化题 | m3 gold | zh15 gold |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in abs_rows:
        md.append(f"| {r['tau']:.2f} | {r['m3_nodes']:.2f} | {r['zh_nodes']:.2f} | "
                  f"{r['m3_keep']:.3f} | {r['zh_keep']:.3f} | {r['m3_changed']} | {r['zh_changed']} | "
                  f"{r['m3_gold']:.3f} | {r['zh_gold']:.3f} |")
    md.append("\n**有效起点（首个 keep<0.999 或变化题>0 的 τ）**："
              f"m3 = {onset3}，zh15 = {onsetz}。")
    md.append("\n**同一 keep 目标下需要的绝对 τ**：\n")
    md.append("| 目标 keep | m3 τ | zh15 τ | 差(zh15−m3) | m3 实际 keep | zh15 实际 keep |")
    md.append("|---:|---:|---:|---:|---:|---:|")
    for r in matched:
        md.append(f"| {r['target_keep']:.2f} | {r['m3_tau']} | {r['zh_tau']} | "
                  f"{r['tau_diff_zh_minus_m3']} | "
                  f"{r['m3_actual_keep']} | {r['zh_actual_keep']} |")
    md.append(f"\n- 同一绝对 τ 下 keep 差距：均值 {data['summary']['abs_same_tau_keep_gap_mean']:.3f}、"
              f"最大 {data['summary']['abs_same_tau_keep_gap_max']:.3f}；"
              f"节点数差距均值 {data['summary']['abs_same_tau_nodes_gap_mean']:.2f}、"
              f"最大 {data['summary']['abs_same_tau_nodes_gap_max']:.2f}。\n")

    md.append("## 3. 分位点模式 q（同一 nominal keep）\n")
    md.append("| q | m3 节点 | zh15 节点 | m3 keep | zh15 keep | m3 变化题 | zh15 变化题 | m3 gold | zh15 gold |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in pct_rows:
        md.append(f"| {r['q']} | {r['m3_nodes']:.2f} | {r['zh_nodes']:.2f} | "
                  f"{r['m3_keep']:.3f} | {r['zh_keep']:.3f} | {r['m3_changed']} | {r['zh_changed']} | "
                  f"{r['m3_gold']:.3f} | {r['zh_gold']:.3f} |")
    md.append(f"\n- 同一 q 下 keep 差距：均值 {data['summary']['pct_same_q_keep_gap_mean']:.3f}、"
              f"最大 {data['summary']['pct_same_q_keep_gap_max']:.3f}；"
              f"节点数差距均值 {data['summary']['pct_same_q_nodes_gap_mean']:.2f}、"
              f"最大 {data['summary']['pct_same_q_nodes_gap_max']:.2f}；"
              f"gold 差距均值 {data['summary']['pct_same_q_gold_gap_mean']:.3f}、"
              f"最大 {data['summary']['pct_same_q_gold_gap_max']:.3f}。\n")

    md_path = ROOT / OUT_MD
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n[E16-cross] wrote {out_path} and {md_path}")


if __name__ == "__main__":
    main()
