# -*- coding: utf-8 -*-
"""逐维报表：四维 rubric 的均值、bootstrap CI、配对检验与按维度信度。

背景
----
总分与 U 只是汇总；四维化后，论文的主结论必须逐维呈现。本脚本直接读现有
judge JSON（不重跑 judge），统一输出：

- 每个 judge × 系统 × 维度的均值与 95% CI；
- 指定对照的逐维配对差（bootstrap CI + Wilcoxon + rank-biserial r）；
- 每个维度的 ICC(2,k) 与 Krippendorff α（对象 = 题×系统，评分者 = judge）；
- E5 额外按 intent（vent / plan / recommend）拆分。

用法
----
    python -m eval.dim_report
    python -m eval.dim_report --out eval/outputs/dim_report.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from eval.stats_report import (
    boot_mean_ci,
    icc_2k,
    krippendorff_alpha_ordinal,
    paired_stats,
)

ROOT = Path(__file__).resolve().parent.parent
DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]
E5_DIMS = ["意图贴合度", "记忆丰富度", "易理解性", "用户建模度"]

# 文件名里的 judge 简称
JUDGE_KEYS = {
    "qwen": "qwen3.8-flash",
    "deepseek": "deepseek-v4-flash",
    "gpt": "gpt-5.6-luna",
    "gpt_common": "gpt-5.6-luna",
}


def _load(path: str) -> Optional[Dict[str, Any]]:
    p = ROOT / path
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _judge_of(path: str) -> str:
    stem = Path(path).stem
    for key, name in JUDGE_KEYS.items():
        if stem.endswith("_" + key):
            return name
    return stem


def _rows(path: str, use_label_map: bool) -> Optional[Dict[str, Dict[str, Any]]]:
    data = _load(path)
    if not data:
        return None
    out = {}
    for r in data.get("results", []):
        rr = dict(r)
        if use_label_map:
            inv = {v: k for k, v in (r.get("label_map") or {}).items()}
            if not inv:
                continue
            rr["scores"] = {inv.get(k, k): v for k, v in r.get("scores", {}).items()}
        out[str(r["query_id"])] = rr
    return out


def _experiment(
    name: str,
    files: List[str],
    systems: List[str],
    pairs: List[tuple[str, str]],
    dims: List[str],
    use_label_map: bool,
    exclude_abstention: bool = False,
    group_by: Optional[str] = None,
) -> Dict[str, Any]:
    rows_by_judge: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for f in files:
        rows = _rows(f, use_label_map)
        if rows is None:
            continue
        if exclude_abstention:
            rows = {q: r for q, r in rows.items() if r.get("category") != "abstention"}
        if rows:
            rows_by_judge[_judge_of(f)] = rows
    if not rows_by_judge:
        return {"meta": {"name": name, "skipped": "no files"}}

    common = set.intersection(*[set(r) for r in rows_by_judge.values()])
    judges = list(rows_by_judge)
    systems = [s for s in systems
               if all(any(s in rec["scores"] for rec in rows_by_judge[j].values())
                      for j in judges)]
    qids = sorted(common)
    out: Dict[str, Any] = {
        "meta": {
            "name": name,
            "judges": judges,
            "systems": systems,
            "n_queries": len(qids),
            "dims": dims,
        }
    }

    def block(sub_qids: List[str]) -> Dict[str, Any]:
        means: Dict[str, Any] = {}
        pair_out: Dict[str, Any] = {}
        for j in judges:
            means[j] = {}
            for s in systems:
                vals = [rows_by_judge[j][q]["scores"][s] for q in sub_qids
                        if s in rows_by_judge[j][q]["scores"]]
                if not vals:
                    continue
                means[j][s] = {}
                for d in dims:
                    xs = [v[d] for v in vals if d in v]
                    if not xs:
                        continue
                    lo, hi = boot_mean_ci(xs)
                    means[j][s][d] = {"mean": float(np.mean(xs)),
                                      "ci95": [lo, hi], "n": len(xs)}
            pair_out[j] = {}
            for a, b in pairs:
                pair_out[j][f"{a} - {b}"] = {}
                for d in dims:
                    xs, ys = [], []
                    for q in sub_qids:
                        ra = rows_by_judge[j][q]["scores"].get(a) or {}
                        rb = rows_by_judge[j][q]["scores"].get(b) or {}
                        if d in ra and d in rb:
                            xs.append(ra[d])
                            ys.append(rb[d])
                    if len(xs) >= 2:
                        pair_out[j][f"{a} - {b}"][d] = paired_stats(xs, ys)

        reliability = {}
        for d in dims:
            mat = []
            for q in sub_qids:
                for s in systems:
                    vals = []
                    ok = True
                    for j in judges:
                        rec = rows_by_judge[j][q]["scores"].get(s) or {}
                        if d not in rec:
                            ok = False
                            break
                        vals.append(rec[d])
                    if ok and len(vals) == len(judges):
                        mat.append(vals)
            if len(mat) >= 2 and len(judges) >= 2:
                M = np.asarray(mat, dtype=float)
                icc, _ = icc_2k(M)
                reliability[d] = {
                    "icc2k": float(icc),
                    "krippendorff_alpha_ordinal": float(krippendorff_alpha_ordinal(M)),
                    "n_units": int(M.shape[0]),
                }
        return {"means": means, "pairs": pair_out, "reliability": reliability}

    out.update(block(qids))
    if group_by:
        groups = {}
        for g in sorted({rows_by_judge[judges[0]][q].get(group_by) for q in qids}):
            sub = [q for q in qids if rows_by_judge[judges[0]][q].get(group_by) == g]
            groups[str(g)] = block(sub)
        out["by_" + group_by] = groups
    return out


EXPERIMENTS = [
    dict(
        name="e1",
        files=[f"eval/outputs/e1/judge_e1_v2_{j}.json" for j in ("qwen", "deepseek", "gpt")],
        systems=["Ariadne", "Graphiti", "Mem0"],
        pairs=[("Ariadne", "Graphiti"), ("Ariadne", "Mem0")],
        dims=DIMS,
        use_label_map=False,
        exclude_abstention=True,
    ),
    dict(
        name="e3",
        files=[f"eval/outputs/e3/judge_e3_v2_{j}.json" for j in ("qwen", "deepseek", "gpt")],
        systems=["par_story", "par_raw", "vector_raw"],
        pairs=[("par_story", "vector_raw"), ("par_raw", "vector_raw"),
               ("par_story", "par_raw")],
        dims=DIMS,
        use_label_map=True,
    ),
    dict(
        name="e4_purpose_natural",
        files=[f"eval/outputs/e4/judge_e4_purpose_relevance_{j}.json"
               for j in ("qwen", "deepseek", "gpt")],
        systems=["full", "no_purpose", "random_purpose"],
        pairs=[("full", "no_purpose"), ("full", "random_purpose")],
        dims=DIMS,
        use_label_map=True,
    ),
    dict(
        name="e4_purpose_equal",
        files=[f"eval/outputs/e4/judge_e4_purpose_eq_{j}.json"
               for j in ("qwen", "deepseek", "gpt_common")],
        systems=["full", "no_purpose", "random_purpose"],
        pairs=[("full", "no_purpose")],
        dims=DIMS,
        use_label_map=True,
    ),
    dict(
        name="e4_structure_natural",
        files=[f"eval/outputs/e4/judge_e4_structure_relevance_{j}.json"
               for j in ("qwen", "deepseek", "gpt")],
        systems=["full", "no_jump_axis", "no_peak_band"],
        pairs=[("full", "no_jump_axis"), ("full", "no_peak_band")],
        dims=DIMS,
        use_label_map=True,
    ),
    dict(
        name="e4_structure_equal",
        files=[f"eval/outputs/e4/judge_e4_structure_eq_{j}.json"
               for j in ("qwen", "deepseek", "gpt")],
        systems=["full", "no_jump_axis", "no_peak_band"],
        pairs=[("full", "no_jump_axis"), ("full", "no_peak_band")],
        dims=DIMS,
        use_label_map=True,
    ),
    dict(
        name="e5",
        files=[f"eval/outputs/e5/judge_e5_current_{j}.json" for j in ("qwen", "deepseek")],
        systems=["par", "vector_purpose"],
        pairs=[("par", "vector_purpose")],
        dims=E5_DIMS,
        use_label_map=True,
        group_by="intent",
    ),
    dict(
        name="e16",
        files=[f"eval/outputs/e16/judge_e16_tau_{j}.json" for j in ("qwen", "deepseek")],
        systems=["injected_0.00", "injected_0.30", "injected_0.45", "injected_0.55",
                 "no_purpose", "inferred_0.30", "inferred_0.45"],
        pairs=[("injected_0.00", "injected_0.30"),
               ("injected_0.00", "injected_0.45"),
               ("injected_0.00", "injected_0.55")],
        dims=DIMS,
        use_label_map=True,
        exclude_abstention=True,
    ),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="四维逐维统计")
    ap.add_argument("--out", default="eval/outputs/dim_report.json")
    args = ap.parse_args()
    report = {cfg["name"]: _experiment(**cfg) for cfg in EXPERIMENTS}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[dim-report] wrote {out}")
    for name, exp in report.items():
        meta = exp.get("meta", {})
        print(f"  {name}: n={meta.get('n_queries', '-')} "
              f"judges={len(meta.get('judges', []))} systems={len(meta.get('systems', []))}")


if __name__ == "__main__":
    main()
