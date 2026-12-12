# -*- coding: utf-8 -*-
"""收尾：对已有 judge 结果计算 Krippendorff α（ordinal，逐维度）。

只读现有产物，不发 API 请求。对象 = (query, condition)，评分者 = qwen/deepseek。

用法：python -m eval.analyze_judge_agreement
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.stats_report import krippendorff_alpha_ordinal

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/outputs/band_participation"
DIMS5 = ["覆盖度", "群体建模度", "话题延续性", "相关性", "易理解性"]

# (标签, ctx 文件, qwen judge 文件, deepseek judge 文件)
SETS = [
    ("taudelta(4臂)", "context_multiuser_taudelta.json",
     "judge_multiuser_taudelta_qwen.json", "judge_multiuser_taudelta_deepseek.json"),
    ("peakband(4臂)", "context_multiuser_peakband.json",
     "judge_multiuser_peakband_qwen.json", "judge_multiuser_peakband_deepseek.json"),
    ("budget_k15(3臂)", "context_multiuser_budget_k15.json",
     "judge_multiuser_budget_k15_qwen.json", "judge_multiuser_budget_k15_deepseek.json"),
    ("budget_k30(3臂)", "context_multiuser_budget_k30.json",
     "judge_multiuser_budget_k30_qwen.json", "judge_multiuser_budget_k30_deepseek.json"),
]


def load_scores(path: Path):
    d = json.loads(path.read_text(encoding="utf-8"))
    return {r["query_id"]: (r.get("scores") or {}) for r in d["results"]}


def main() -> int:
    payload = {}
    for tag, ctx_name, q_name, d_name in SETS:
        ctx = json.loads((OUT / ctx_name).read_text(encoding="utf-8"))
        lm = {r["query_id"]: (r.get("label_map") or {}) for r in ctx["queries"]}
        sq, sd = load_scores(OUT / q_name), load_scores(OUT / d_name)
        result = {}
        for dim in DIMS5:
            rows = []
            for qid, mapping in lm.items():
                for cond, label in mapping.items():
                    a = (sq.get(qid, {}).get(label) or {})
                    b = (sd.get(qid, {}).get(label) or {})
                    va, vb = a.get(dim), b.get(dim)
                    if va and vb:
                        rows.append([float(va), float(vb)])
            if len(rows) < 3:
                result[dim] = {"alpha": None, "n": len(rows)}
                continue
            m = np.array(rows)
            result[dim] = {"alpha": round(float(krippendorff_alpha_ordinal(m)), 3),
                           "n": len(rows),
                           "mean_abs_diff": round(float(np.abs(m[:, 0] - m[:, 1]).mean()), 3)}
        payload[tag] = result
        print(f"\n== {tag} ==")
        for dim, v in result.items():
            print(f"  {dim:<8} α={v['alpha']} n={v['n']} |diff|={v.get('mean_abs_diff')}")

    p = OUT / "judge_agreement_alpha.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[alpha] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
