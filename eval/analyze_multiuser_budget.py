# -*- coding: utf-8 -*-
"""固定预算 K 三臂汇总：显式目的 / 关闭目的 / 随机目的。

只统计"三臂都恰好用满 K 节点"的查询（真等预算）；其余查询单列计数。

用法：python -m eval.analyze_multiuser_budget
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval/outputs/band_participation"
DIMS = ["覆盖度", "群体建模度", "话题延续性", "相关性", "易理解性"]
W = [0.35, 0.30, 0.15, 0.10, 0.10]
MODES = ["purpose_explicit", "purpose_blind", "purpose_random"]
K_VALUES = [15, 30]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default="qwen,deepseek")
    args = ap.parse_args()
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]

    payload = {}
    for K in K_VALUES:
        ctx = json.loads((OUT / f"context_multiuser_budget_k{K}.json").read_text(encoding="utf-8"))
        rows_by_qid = {r["query_id"]: r for r in ctx["queries"]}
        # 真等预算子集：三臂都 == K
        full = [qid for qid, r in rows_by_qid.items()
                if all((r["cond_stats"].get(m) or {}).get("n_nodes") == K for m in MODES)]
        print(f"\n===== K={K}：真等预算查询 {len(full)}/{len(ctx['queries'])} =====")
        payload[K] = {}
        for j in judges:
            p = OUT / f"judge_multiuser_budget_k{K}_{j}.json"
            if not p.exists():
                print(f"  缺 {p.name}")
                continue
            data = json.loads(p.read_text(encoding="utf-8"))
            acc = {m: [] for m in MODES}
            for r in data["results"]:
                if r["query_id"] not in full:
                    continue
                lm = rows_by_qid[r["query_id"]]["label_map"]
                for mode in MODES:
                    sc = (r.get("scores") or {}).get(lm[mode])
                    if sc:
                        acc[mode].append(sc)
            table = {}
            for mode, rows in acc.items():
                n = len(rows)
                mm = {d: round(sum(x.get(d, 0) for x in rows) / n, 3) for d in DIMS}
                u = round(sum(mm[d] * w for d, w in zip(DIMS, W)), 3)
                table[mode] = {"U": u, "dims": mm, "n": n}
            print(f"  [{j}]")
            for mode in MODES:
                t = table[mode]
                print(f"    {mode:<16} U={t['U']} n={t['n']} " +
                      " ".join(f"{d[:2]}={t['dims'][d]}" for d in DIMS))
            du_b = round(table["purpose_explicit"]["U"] - table["purpose_blind"]["U"], 3)
            du_r = round(table["purpose_explicit"]["U"] - table["purpose_random"]["U"], 3)
            print(f"    ΔU(显式−关闭)={du_b:+.3f}   ΔU(显式−随机)={du_r:+.3f}")
            payload[K][j] = {"table": table, "dU_blind": du_b, "dU_random": du_r}

        if len(payload[K]) >= 2:
            print(f"  [双 judge 平均 U]")
            for mode in MODES:
                avg = round(statistics.mean(t["table"][mode]["U"]
                                            for t in payload[K].values()), 3)
                print(f"    {mode:<16} U={avg}")
            ub = statistics.mean(t["dU_blind"] for t in payload[K].values())
            ur = statistics.mean(t["dU_random"] for t in payload[K].values())
            print(f"    ΔU(显式−关闭)={ub:+.3f}   ΔU(显式−随机)={ur:+.3f}  "
                  f"（|ΔU|≤0.15 视为同档）")

    p = OUT / "analyze_multiuser_budget.json"
    p.write_text(json.dumps({"K_values": K_VALUES, "modes": MODES, "results": payload},
                            ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[budget] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
