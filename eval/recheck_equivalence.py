# -*- coding: utf-8 -*-
"""收尾：用配对 bootstrap 复核"同档"结论（替代再跑 60 条）。

对已有双 judge 结果，按题计算 ΔU，再对题做 bootstrap（5000 次，seed 42）。
|ΔU|≤0.15 为等价类；同时给出 95% CI 是否跨 0。

覆盖：
- taudelta：δ=.10 − δ=.05（τ=.30）
- peakband：band10 − band05
- budget K15/K30：显式目的 − 关闭目的

用法：python -m eval.recheck_equivalence
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/outputs/band_participation"
DIMS = ["覆盖度", "群体建模度", "话题延续性", "相关性", "易理解性"]
W = [0.35, 0.30, 0.15, 0.10, 0.10]
N_BOOT = 5000


def u_of(scores: dict) -> float | None:
    if not scores or any(d not in scores for d in DIMS):
        return None
    return sum(float(scores[d]) * w for d, w in zip(DIMS, W))


def paired_deltas(ctx_name, judge_names, cond_a, cond_b):
    """返回每题 ΔU（a−b，双 judge 平均）列表"""
    ctx = json.loads((OUT / ctx_name).read_text(encoding="utf-8"))
    lm = {r["query_id"]: r.get("label_map") or {} for r in ctx["queries"]}
    judges = []
    for name in judge_names:
        p = OUT / name
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        judges.append({r["query_id"]: (r.get("scores") or {}) for r in d["results"]})
    deltas, per_judge = [], {i: [] for i in range(len(judges))}
    for qid, mapping in lm.items():
        vals = []
        for i, j in enumerate(judges):
            a = u_of(j.get(qid, {}).get(mapping.get(cond_a)))
            b = u_of(j.get(qid, {}).get(mapping.get(cond_b)))
            if a is None or b is None:
                continue
            vals.append(a - b)
            per_judge[i].append(a - b)
        if vals:
            deltas.append(float(np.mean(vals)))
    return deltas, per_judge


def boot(deltas, seed=42):
    rng = np.random.default_rng(seed)
    x = np.array(deltas)
    means = [float(np.mean(rng.choice(x, size=len(x), replace=True)))
             for _ in range(N_BOOT)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(x.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "frac_pos": round(float(np.mean(np.array(means) > 0)), 3), "n": len(x)}


def main() -> int:
    JQ, JD = "qwen", "deepseek"
    jobs = [
        ("taudelta δ.10−δ.05 (τ=.30)", "context_multiuser_taudelta.json",
         [f"judge_multiuser_taudelta_{JQ}.json", f"judge_multiuser_taudelta_{JD}.json"],
         "tau0.30_d0.10", "tau0.30_d0.05"),
        ("peakband band10−band05", "context_multiuser_peakband.json",
         [f"judge_multiuser_peakband_{JQ}.json", f"judge_multiuser_peakband_{JD}.json"],
         "band10", "band05"),
        ("budget K15 显式−关闭", "context_multiuser_budget_k15.json",
         [f"judge_multiuser_budget_k15_{JQ}.json", f"judge_multiuser_budget_k15_{JD}.json"],
         "purpose_explicit", "purpose_blind"),
        ("budget K30 显式−关闭", "context_multiuser_budget_k30.json",
         [f"judge_multiuser_budget_k30_{JQ}.json", f"judge_multiuser_budget_k30_{JD}.json"],
         "purpose_explicit", "purpose_blind"),
        ("relative δ ratio0.9−abs0.05", "context_multiuser_relative_judge.json",
         [f"judge_multiuser_relative_{JQ}.json", f"judge_multiuser_relative_{JD}.json"],
         "ratio0.9", "abs0.05"),
        ("pct50 − abs τ.45", "context_multiuser_tau_judge.json",
         [f"judge_multiuser_tau_{JQ}.json", f"judge_multiuser_tau_{JD}.json"],
         "pct50", "abs0.45"),
    ]
    payload = {}
    for tag, ctx, judges, a, b in jobs:
        deltas, per_judge = paired_deltas(ctx, judges, a, b)
        if not deltas:
            print(f"\n== {tag} == 无可用配对")
            continue
        st = boot(deltas)
        print(f"\n== {tag} ==")
        print(f"  ΔU={st['mean']:+.3f}  95%CI[{st['ci95'][0]:+.3f}, {st['ci95'][1]:+.3f}]  "
              f"P(Δ>0)={st['frac_pos']}  n={st['n']}  （等价类阈 ±0.15）")
        for i, vals in per_judge.items():
            if vals:
                print(f"    judge{i}: {np.mean(vals):+.3f}")
        payload[tag] = {"bootstrap": st,
                        "per_judge": [round(float(np.mean(v)), 3) for v in per_judge.values() if v]}
    p = OUT / "recheck_equivalence.json"
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[recheck] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
