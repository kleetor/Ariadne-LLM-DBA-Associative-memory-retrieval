# -*- coding: utf-8 -*-
"""E16 逐题阈值谱诊断（节点级，无 judge）。

对 m3 / bge-large-zh-v1.5 的每条查询计算 purpose–node 余弦谱：
- 逐题 min/max/分位点/range/IQR；
- 绝对 τ 扫描（0.30–0.65 step 0.01）下每题的低于阈值节点数、生效区间与阶梯跳变；
- 相邻余弦空隙/簇统计（gap > 0.05 记为断开）；
- 模型间分布宽度与生效区间平移对照。

输出：eval/outputs/e16_fine/e16_threshold_behavior.json / .md
"""

from __future__ import annotations

import json
import pickle
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
OUT_JSON = "eval/outputs/e16_fine/e16_threshold_behavior.json"
OUT_MD = "eval/outputs/e16_fine/e16_threshold_behavior.md"
TAUS = [round(0.30 + 0.01 * i, 2) for i in range(36)]
MODELS = {
    "m3": ("eval/outputs/e16_fine/_query_cache.pkl", "eval/.cache/comprehensive_vectors.pkl"),
    "zh15": ("eval/outputs/e16_fine/_query_cache_zh15.pkl", "eval/.cache/comprehensive_zh15_vectors.pkl"),
}


def load_json(p):
    return json.load(open(ROOT / p, encoding="utf-8"))


def load_pkl(p):
    return pickle.loads((ROOT / p).read_bytes())


def main() -> None:
    qs = [q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]
          if q.get("category") != "abstention"]
    out: Dict[str, Any] = {"meta": {"experiment": "E16/threshold-spectrum", "taus": TAUS,
                                    "n_queries": len(qs)}, "models": {}}
    md = ["# E16 逐题阈值谱与阶梯行为（m3 vs bge-large-zh-v1.5）\n"]

    for mk, (qc_path, vec_path) in MODELS.items():
        qc = load_pkl(qc_path)
        vecs = load_pkl(vec_path)
        ids = sorted(vecs.keys())
        M = np.array([vecs[i] for i in ids], dtype=float)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        per_q: List[Dict[str, Any]] = []
        for q in qs:
            qid = str(q["id"])
            pv = np.asarray(qc[qid]["pvec"], dtype=float)
            pv = pv / (np.linalg.norm(pv) + 1e-8)
            cos = np.sort(M @ pv)
            n = cos.size
            below = {f"{t:.2f}": int((cos < t).sum()) for t in TAUS}
            frac = {k: round(v / n, 4) for k, v in below.items()}
            nz = [t for t in TAUS if below[f"{t:.2f}"] > 0]
            allc = [t for t in TAUS if below[f"{t:.2f}"] >= n]
            diffs = np.diff(cos)
            gaps = diffs[diffs > 0.05]
            steps = [below[f"{TAUS[i]:.2f}"] - below[f"{TAUS[i-1]:.2f}"] for i in range(1, len(TAUS))]
            per_q.append({
                "qid": qid,
                "min": round(float(cos.min()), 4), "max": round(float(cos.max()), 4),
                "p10": round(float(np.percentile(cos, 10)), 4),
                "p25": round(float(np.percentile(cos, 25)), 4),
                "p50": round(float(np.percentile(cos, 50)), 4),
                "p75": round(float(np.percentile(cos, 75)), 4),
                "p90": round(float(np.percentile(cos, 90)), 4),
                "range": round(float(cos.max() - cos.min()), 4),
                "iqr": round(float(np.percentile(cos, 75) - np.percentile(cos, 25)), 4),
                "below_count": below,
                "below_fraction": frac,
                "active_tau_first": nz[0] if nz else None,
                "all_below_tau_first": allc[0] if allc else None,
                "max_step_count": int(max(steps)) if steps else 0,
                "max_step_tau": TAUS[1 + int(np.argmax(steps))] if steps else None,
                "n_gaps_gt_005": int(gaps.size),
                "max_gap": round(float(gaps.max()), 4) if gaps.size else 0.0,
                "mean_gap_gt_005": round(float(gaps.mean()), 4) if gaps.size else 0.0,
            })
        # aggregate
        def mean_key(k):
            return round(st.mean(x[k] for x in per_q), 4)
        agg = {
            "cosine": {k: mean_key(k) for k in ["min", "p10", "p25", "p50", "p75", "p90", "max", "range", "iqr"]},
            "active_tau_first": {
                "mean": round(st.mean([x["active_tau_first"] for x in per_q if x["active_tau_first"] is not None]), 3),
                "none_q": sum(1 for x in per_q if x["active_tau_first"] is None),
            },
            "all_below_tau_first": {
                "mean": round(st.mean([x["all_below_tau_first"] for x in per_q if x["all_below_tau_first"] is not None]), 3),
                "none_q": sum(1 for x in per_q if x["all_below_tau_first"] is None),
            },
            "gaps": {
                "n_gaps_gt_005_mean": mean_key("n_gaps_gt_005"),
                "max_gap_mean": mean_key("max_gap"),
                "mean_gap_gt_005_mean": mean_key("mean_gap_gt_005"),
            },
            "by_tau": {},
        }
        for t in TAUS:
            k = f"{t:.2f}"
            counts = [x["below_count"][k] for x in per_q]
            agg["by_tau"][k] = {
                "mean_below": round(st.mean(counts), 2),
                "mean_below_frac": round(st.mean(x["below_fraction"][k] for x in per_q), 4),
                "affected_q_any": sum(1 for x in per_q if x["below_count"][k] > 0),
                "fully_cut_q": sum(1 for x in per_q if x["below_count"][k] >= 163),
                "noop_q": sum(1 for x in per_q if x["below_count"][k] == 0),
            }
        out["models"][mk] = {"aggregate": agg, "per_query": per_q}

    # comparison summary
    m3 = out["models"]["m3"]["aggregate"]; zh = out["models"]["zh15"]["aggregate"]
    out["comparison"] = {
        "median_cosine_mean_over_queries": {"m3": m3["cosine"]["p50"], "zh15": zh["cosine"]["p50"]},
        "mean_range": {"m3": m3["cosine"]["range"], "zh15": zh["cosine"]["range"]},
        "mean_iqr": {"m3": m3["cosine"]["iqr"], "zh15": zh["cosine"]["iqr"]},
        "first_active_tau_mean": {"m3": m3["active_tau_first"]["mean"], "zh15": zh["active_tau_first"]["mean"]},
        "all_below_tau_mean": {"m3": m3["all_below_tau_first"]["mean"], "zh15": zh["all_below_tau_first"]["mean"]},
        "gaps_mean": {"m3": m3["gaps"], "zh15": zh["gaps"]},
    }
    (ROOT / OUT_JSON).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md.append("| 模型 | 均值余弦 | 平均 range | 平均 IQR | 首次生效 τ 均值 | 全切 τ 均值 | gap>0.05 数/题 | 最大 gap 均值 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for mk in ["m3", "zh15"]:
        c = out["models"][mk]["aggregate"]["cosine"]
        a = out["models"][mk]["aggregate"]
        md.append(f"| {mk} | {c['p50']:.4f} | {c['range']:.4f} | {c['iqr']:.4f} | "
                  f"{a['active_tau_first']['mean']:.3f} | {a['all_below_tau_first']['mean']:.3f} | "
                  f"{a['gaps']['n_gaps_gt_005_mean']:.1f} | {a['gaps']['max_gap_mean']:.4f} |")
    md.append("\n## 各 τ 档位受影响题数（全图 163 节点）\n")
    md.append("| τ | m3 均切节点 | m3 生效题(部分/全切) | zh15 均切节点 | zh15 生效题(部分/全切) |")
    md.append("|---:|---:|---:|---:|---:|")
    for t in TAUS:
        k = f"{t:.2f}"
        a = out["models"]["m3"]["aggregate"]["by_tau"][k]
        b = out["models"]["zh15"]["aggregate"]["by_tau"][k]
        md.append(f"| {t:.2f} | {a['mean_below']:.1f} | {a['affected_q_any']}/{a['fully_cut_q']} | "
                  f"{b['mean_below']:.1f} | {b['affected_q_any']}/{b['fully_cut_q']} |")
    (ROOT / OUT_MD).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON} and {OUT_MD}")
    for mk in ["m3", "zh15"]:
        a = out["models"][mk]["aggregate"]
        print(mk, "cos", a["cosine"], "active", a["active_tau_first"], "all", a["all_below_tau_first"],
              "gaps", a["gaps"])


if __name__ == "__main__":
    main()
