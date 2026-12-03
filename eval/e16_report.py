# -*- coding: utf-8 -*-
"""E16 τ 曲线汇总：四维(τ)、U(τ)、节点数、过滤保留率、τ*。

输入
----
- `--ctx eval/outputs/e16/context_e16_tau.json`
- `--stats eval/outputs/e16/stats_e16_tau.json`（stats_report 产物，含 dims/utility）

输出
----
`eval/outputs/e16/report.json`

用法
----
    python -m eval.e16_report
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]
ORDER = ["injected_0.00", "injected_0.30", "injected_0.45", "injected_0.55",
         "inferred_0.30", "inferred_0.45", "no_purpose"]


def _local(ctx_path: Path) -> Dict[str, Dict[str, float]]:
    with open(ctx_path, encoding="utf-8") as f:
        data = json.load(f)
    agg: Dict[str, Dict[str, list]] = {}
    for row in data["queries"]:
        inv = {lab: arm for arm, lab in (row.get("label_map") or {}).items()}
        for lab, block in (row.get("systems") or {}).items():
            arm = inv.get(lab, lab)
            x = agg.setdefault(arm, {"nodes": [], "chars": [], "fin": 0, "fout": 0})
            x["nodes"].append(int(block.get("n_nodes") or 0))
            x["chars"].append(len(block.get("story") or ""))
            x["fin"] += int(block.get("filter_in") or 0)
            x["fout"] += int(block.get("filter_out") or 0)
    out = {}
    for arm, x in agg.items():
        out[arm] = {
            "n_nodes": round(statistics.mean(x["nodes"]), 2),
            "chars": round(statistics.mean(x["chars"]), 1),
            "keep_rate": round(x["fout"] / x["fin"], 3) if x["fin"] else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 τ 曲线汇总")
    ap.add_argument("--ctx", default="eval/outputs/e16/context_e16_tau.json")
    ap.add_argument("--stats", default="eval/outputs/e16/stats_e16_tau.json")
    ap.add_argument("--out", default="eval/outputs/e16/report.json")
    args = ap.parse_args()

    with open(ROOT / args.stats, encoding="utf-8") as f:
        stats = json.load(f)
    local = _local(ROOT / args.ctx)
    dims = stats.get("dims") or {}
    utility = stats.get("utility") or {}

    report = {"arms": {}, "by_judge": {}, "tau_star": {}}
    for arm in ORDER:
        report["arms"][arm] = local.get(arm, {})
    for judge, arms in dims.items():
        rows = {}
        for arm in ORDER:
            if arm not in arms:
                continue
            rows[arm] = {
                "U": (utility.get(judge) or {}).get(arm),
                **{d: round(arms[arm][d], 2) for d in DIMS},
                **(local.get(arm) or {}),
            }
        report["by_judge"][judge] = rows
        injected = [a for a in ORDER if a.startswith("injected_") and a in rows]
        if injected:
            best = max(injected, key=lambda a: rows[a]["U"] or 0)
            report["tau_star"][judge] = {"arm": best, "U": rows[best]["U"],
                                         "tau": float(best.split("_")[1])}

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for judge, rows in report["by_judge"].items():
        print(f"\n[{judge}]  τ*={report['tau_star'].get(judge)}")
        print(f"{'arm':16s} {'U':>6s} {'rich':>6s} {'ease':>6s} {'model':>6s} {'rel':>6s} "
              f"{'nodes':>6s} {'keep':>6s}")
        for arm in ORDER:
            if arm not in rows:
                continue
            r = rows[arm]
            print(f"{arm:16s} {r['U']:6.2f} {r['记忆丰富度']:6.2f} {r['易理解性']:6.2f} "
                  f"{r['用户建模度']:6.2f} {r['相关性']:6.2f} {r['n_nodes']:6.1f} "
                  f"{str(r.get('keep_rate')):>6s}")
    print(f"\n[E16] wrote {out}")


if __name__ == "__main__":
    main()
