# -*- coding: utf-8 -*-
"""汇总 E16 细网格 / mc=1 / 绝对 τ judge / 多用户 / 稳定性产物并输出 JSON。

输出：
- eval/outputs/e16_fine/e16_fine_summary.json
- eval/outputs/e16_fine/e16_fine_equivalence.json
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
BDIR = ROOT / "eval/outputs/e16_fine"


def load(name: str) -> Any:
    return json.loads((BDIR / name).read_text(encoding="utf-8"))


def load_opt(name: str) -> Any:
    p = BDIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _means(st: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for j, arms in st["means"].items():
        out[j] = {a: round(v["mean"], 3) for a, v in arms.items()}
    return out


def _dims(st: Dict[str, Any]) -> Dict[str, Any]:
    return {j: {a: {k: round(x, 2) for k, x in v.items()} for a, v in arms.items()}
            for j, arms in st["dims"].items()}


def _util(st: Dict[str, Any]) -> Dict[str, Any]:
    return {j: {a: round(v, 3) for a, v in arms.items()} for j, arms in st["utility"].items()}


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    g3 = load("grid_node_stats.json")
    gz = load("grid_node_stats_zh15.json")
    filt = load("filtered_nodes.json")
    cross = load("cross_embedding.json")
    sweep = load("percentile_sweep.json")
    st_m3 = load("stats_e16_mc1.json")
    st_zh = load("stats_e16_mc1_zh15.json")
    st_eq = load("stats_e16_mc1_eqsize.json")
    st_abs = load("stats_e16_abs_fine.json")
    mu = load("multiuser_mc1_report.json")
    stab = load("stability_e16_mc1.json")
    thr = load("e16_threshold_behavior.json")
    dim_m3 = load("dim_pairs_e16_mc1.json")
    dim_eq = load("dim_pairs_e16_mc1_eqsize.json")
    dim_abs = load("dim_pairs_e16_abs_fine.json")
    st_eq4 = load_opt("stats_e16_eqsize4.json")
    dim_eq4 = load_opt("dim_pairs_e16_eqsize4.json")
    qc = load_opt("e16_quantile_compare.json")
    pm = load_opt("e16_tau_pct_mapping.json")
    stab_full = load_opt("stability_e16_mc1_full.json")

    summary = {
        "meta": {
            "experiment": "E16 fine-grid and validation summary",
            "date": "2027-01-01",
            "code_commit": git_head(),
            "judges": ["qwen3.8-flash", "deepseek-v4-flash"],
            "embedding": ["BAAI/bge-m3", "BAAI/bge-large-zh-v1.5"],
        },
        "decision": {
            "default": "keep purpose_filter_threshold=0.30, percentile disabled (no active node filtering); conservative best on m3",
            "absolute_fine_judge": "6-arm absolute tau judge (0/0.45/0.466/0.499/0.533/0.55) shows monotone total3/U decline; no interior optimum; default tau=0 best",
            "quantile": "mc=1 fixes calibration and cross-model alignment (.214 -> .006 keep gap), but only increases relevance/comprehensibility while lowering richness/modeling and U; equal-size/multiuser/zh15 all agree; user-preference knob only",
            "artifact_tracking": "v0.5.8: statistics/judge layer of eval/outputs/e16_fine archived in repo; context blocks, query caches and grid_node_stats stay gitignored and reproducible via eval/e16_*.py scripts",
        },
        "absolute_fine_node_level": {
            "m3_selected": {k: g3["abs"][k] for k in ["0.0", "0.3", "0.42", "0.45", "0.466", "0.499", "0.55", "0.6"] if k in g3["abs"]},
            "zh15_selected": {k: gz["abs"][k] for k in ["0.0", "0.3", "0.42", "0.45", "0.466", "0.499", "0.55", "0.6"] if k in gz["abs"]},
        },
        "filtered_nodes": {k: {kk: filt["summary"][k].get(kk) for kk in [
            "n_lost", "queries_with_loss", "gold_lost", "queries_losing_gold",
            "lost_high_degree_share", "lost_high_centrality_share",
            "lost_adjacent_to_kept_share", "lost_causal_share"]} for k in filt["summary"]},
        "cross_embedding": {
            "summary": cross.get("summary"),
            "keep_matched": cross.get("absolute", {}).get("keep_matched_tau"),
            "pct_selected": cross.get("percentile", {}).get("selected"),
        },
        "threshold_behavior": {
            "comparison": thr.get("comparison"),
            "m3_aggregate": thr["models"]["m3"]["aggregate"]["cosine"],
            "zh15_aggregate": thr["models"]["zh15"]["aggregate"]["cosine"],
            "m3_first_active_tau": thr["models"]["m3"]["aggregate"]["active_tau_first"],
            "zh15_first_active_tau": thr["models"]["zh15"]["aggregate"]["active_tau_first"],
            "m3_gaps": thr["models"]["m3"]["aggregate"]["gaps"],
            "zh15_gaps": thr["models"]["zh15"]["aggregate"]["gaps"],
        },
        "percentile_sweep": {
            cfg: {
                "m3_keep_mae": sweep["models"]["m3"]["configs"][cfg]["keep_mae_mean"],
                "zh15_keep_mae": sweep["models"]["zh15"]["configs"][cfg]["keep_mae_mean"],
                "cross": sweep["cross_model"][cfg],
            } for cfg in sweep["cross_model"]
        },
        "judge": {
            "absolute_fine_6arm": {
                "means": _means(st_abs), "dims": _dims(st_abs), "utility": _util(st_abs),
                "consistency": st_abs.get("consistency"), "dim_pairs": dim_abs,
            },
            "mc1_natural_m3": {
                "means": _means(st_m3), "dims": _dims(st_m3), "utility": _util(st_m3),
                "consistency": st_m3.get("consistency"), "dim_pairs": dim_m3,
            },
            "mc1_equal_size_m3": {
                "means": _means(st_eq), "dims": _dims(st_eq), "utility": _util(st_eq),
                "consistency": st_eq.get("consistency"), "dim_pairs": dim_eq,
            },
            "mc1_zh15": {
                "means": _means(st_zh), "dims": _dims(st_zh), "utility": _util(st_zh),
                "consistency": st_zh.get("consistency"),
            },
            **({"eqsize4_m3": {
                "means": _means(st_eq4), "dims": _dims(st_eq4), "utility": _util(st_eq4),
                "consistency": st_eq4.get("consistency"), "dim_pairs": dim_eq4,
            }} if st_eq4 else {}),
            "multiuser_mc1": {
                "qwen": mu["qwen"]["arms"],
                "deepseek": mu["deepseek"]["arms"],
                "pairs": {
                    "qwen": {k: v for k, v in mu["qwen"]["pairs"].items() if k != "dims"},
                    "deepseek": {k: v for k, v in mu["deepseek"]["pairs"].items() if k != "dims"},
                },
            },
        },
        "stability": stab,
        **({"stability_full": stab_full} if stab_full else {}),
        **({"quantile_compare": {
            "meta": qc.get("meta"),
            "models": {mk: qc["models"][mk]["by_q"] for mk in qc.get("models", {})},
            "cross_model_same_q": qc.get("cross_model_same_q"),
        }} if qc else {}),
        **({"tau_pct_mapping": {
            "meta": pm.get("meta"),
            "cross_model_same_q": pm.get("cross_model_same_q"),
            "cross_model_summary": pm.get("cross_model_summary"),
            "abs_to_pct": {mk: pm["models"][mk]["abs_to_pct"] for mk in pm.get("models", {})},
        }} if pm else {}),
    }
    (BDIR / "e16_fine_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 同预算/等规模对照的独立摘要（兼容计划中的 e16_fine_equivalence.json）
    eq = {
        "meta": summary["meta"],
        "rule": "per-query min(base,pct25,pct50) nodes; all arms exactly 14.97 nodes on average",
        "arms": ["base", "pct25", "pct50"],
        "stats": {"means": _means(st_eq), "dims": _dims(st_eq), "utility": _util(st_eq)},
        "dim_pairs": dim_eq,
        "conclusion": "base remains best at equal size; percentile only trades richness/modeling for comprehensibility/relevance",
    }
    if st_eq4:
        eq["eqsize4_with_abs499"] = {
            "rule": "per-query min(old target, natural abs tau=0.499 n_nodes); 4 arms strictly equal (mean 11.44 nodes)",
            "arms": ["base", "pct25", "pct50", "tau0.499"],
            "stats": {"means": _means(st_eq4), "dims": _dims(st_eq4), "utility": _util(st_eq4)},
            "dim_pairs": dim_eq4,
        }
    (BDIR / "e16_fine_equivalence.json").write_text(
        json.dumps(eq, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote e16_fine_summary.json and e16_fine_equivalence.json")


if __name__ == "__main__":
    main()
