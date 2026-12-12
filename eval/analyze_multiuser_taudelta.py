# -*- coding: utf-8 -*-
"""多用户 δ×τ 四臂 judge 汇总：逐臂 5 维均值 + 加权 U 的 2×2 网格。

用法：
    python -m eval.analyze_multiuser_taudelta
    python -m eval.analyze_multiuser_taudelta --judges qwen,deepseek
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CTX = "eval/outputs/band_participation/context_multiuser_taudelta.json"
JUDGE_FILES = {
    "qwen": "eval/outputs/band_participation/judge_multiuser_taudelta_qwen.json",
    "deepseek": "eval/outputs/band_participation/judge_multiuser_taudelta_deepseek.json",
}
DIMS = ["覆盖度", "群体建模度", "话题延续性", "相关性", "易理解性"]
WEIGHTS = [0.35, 0.30, 0.15, 0.10, 0.10]
CONDS = [("tau0.30_d0.05", 0.30, 0.05), ("tau0.30_d0.10", 0.30, 0.10),
         ("tau0.45_d0.05", 0.45, 0.05), ("tau0.45_d0.10", 0.45, 0.10)]
TAUS = [0.30, 0.45]
DELTAS = [0.05, 0.10]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="qwen,deepseek")
    args = ap.parse_args()
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]

    ctx = json.loads((ROOT / CTX).read_text(encoding="utf-8"))
    cond_by_qid = {row["query_id"]: row["label_map"] for row in ctx["queries"]}

    per_judge = {}
    for j in judges:
        p = ROOT / JUDGE_FILES[j]
        if not p.exists():
            print(f"[analyze] 缺 {p}，跳过 {j}")
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        acc = {c: {d: [] for d in DIMS} for c, _, _ in CONDS}
        cross = {c: [] for c in acc}
        for row in data["results"]:
            qid = row["query_id"]
            lm = cond_by_qid.get(qid) or row.get("label_map") or {}
            for cond, label in lm.items():
                sc = (row.get("scores") or {}).get(label)
                if not sc:
                    continue
                for d in DIMS:
                    acc[cond][d].append(float(sc.get(d, 0)))
                ctx_row = next(x for x in ctx["queries"] if x["query_id"] == qid)
                cs = ((ctx_row.get("cond_stats") or {}).get(cond) or {}).get("cross_share")
                if cs is not None:
                    cross[cond].append(float(cs))
        table = {}
        for cond, dims in acc.items():
            means = {d: (round(sum(v) / len(v), 3) if v else None) for d, v in dims.items()}
            u = (sum(means[d] * w for d, w in zip(DIMS, WEIGHTS))
                 if all(means[d] is not None for d in DIMS) else None)
            table[cond] = {"dims": means, "U": None if u is None else round(u, 3),
                           "cross_share": round(sum(cross[cond]) / len(cross[cond]), 3)
                           if cross[cond] else None,
                           "n": len(dims[DIMS[0]])}
        per_judge[j] = table

    corner = "τ\\δ"

    def show(title, table):
        print(f"\n{title}")
        print(f"{corner:<8}" + "".join(f"{d:>10}" for d in DELTAS))
        for t in TAUS:
            line = f"{t:<8.2f}"
            for d in DELTAS:
                v = table.get(f"tau{t:.2f}_d{d:.2f}", {}).get("U")
                line += f"{v if v is not None else 'n/a':>10}"
            print(line)

    for j, table in per_judge.items():
        show(f"===== {j} 加权 U =====", table)
        for cond, row in table.items():
            m = row["dims"]
            print(f"  {cond:<14} U={row['U']} | " +
                  " ".join(f"{d[:2]}={m[d]}" for d in DIMS) +
                  f" | cross={row['cross_share']} n={row['n']}")

    if len(per_judge) >= 2:
        avg = {c: round(sum(t[c]["U"] for t in per_judge.values()) / len(per_judge), 3)
               for c in per_judge[list(per_judge)[0]]}
        print(f"\n===== 双 judge 平均 U（judges={list(per_judge)}） =====")
        print(f"{corner:<8}" + "".join(f"{d:>10}" for d in DELTAS))
        for t in TAUS:
            print(f"{t:<8.2f}" + "".join(
                f"{avg[f'tau{t:.2f}_d{d:.2f}']:>10}" for d in DELTAS))
        best = max(avg.items(), key=lambda kv: kv[1])
        print(f"  最高: {best[0]} U={best[1]}")
        base = avg["tau0.30_d0.05"]
        print(f"  与 τ=.30/δ=.05 的差（ΔU≤0.15 视为同档）: " +
              ", ".join(f"{c}={v - base:+.3f}" for c, v in avg.items()))

    out = ROOT / "eval/outputs/band_participation/analyze_multiuser_taudelta.json"
    out.write_text(json.dumps({"per_judge": per_judge}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n[analyze] 已写 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
