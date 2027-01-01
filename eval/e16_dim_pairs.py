# -*- coding: utf-8 -*-
"""E16 补充：逐维配对差（从 judge 产物生成 dim_pairs_*.json）。

用法：
    python -m eval.e16_dim_pairs --judge eval/outputs/e16_fine/judge_e16_eqsize4_qwen.json \
        eval/outputs/e16_fine/judge_e16_eqsize4_deepseek.json \
        --out eval/outputs/e16_fine/dim_pairs_e16_eqsize4.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.stats_report import ALL_DIMS, load_judge, paired_stats  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="逐维配对差")
    ap.add_argument("--judge", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out: Dict[str, Any] = {}
    for path in args.judge:
        model, totals, dims, _ = load_judge(path)
        short = "qwen" if "qwen" in model.lower() else ("deepseek" if "deepseek" in model.lower() else model)
        qids = sorted(totals)
        systems = sorted(totals[qids[0]])
        res: Dict[str, Any] = {}
        for a, b in itertools.combinations(systems, 2):
            key = f"{a}-{b}"
            res[key] = {}
            for d in ALL_DIMS:
                xs, ys = [], []
                for q in qids:
                    va = dims.get(q, {}).get(a, {}).get(d)
                    vb = dims.get(q, {}).get(b, {}).get(d)
                    if va is not None and vb is not None:
                        xs.append(va)
                        ys.append(vb)
                if not xs:
                    continue
                st = paired_stats(xs, ys)
                res[key][d] = {
                    "diff": st["diff"], "ci95": st["diff_ci95"],
                    "w": st["win"], "t": st["tie"], "l": st["loss"],
                    "p": st.get("wilcoxon_p"),
                }
        out[short] = res

    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
