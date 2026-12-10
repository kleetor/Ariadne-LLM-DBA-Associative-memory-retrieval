# -*- coding: utf-8 -*-
"""汇总多用户深度扫描：各 hop 的 5 维均值、加权 U、越界率。"""

import json
from pathlib import Path

from eval.judge_multiuser import DIMS

ROOT = Path(__file__).resolve().parent.parent
CTX = "eval/outputs/band_participation/context_multiuser_depth.json"
JUDGES = {
    "qwen": "eval/outputs/band_participation/judge_multiuser_depth_qwen.json",
    "deepseek": "eval/outputs/band_participation/judge_multiuser_depth_deepseek.json",
}
WEIGHTS = {"覆盖度": 0.35, "群体建模度": 0.30, "话题延续性": 0.15, "相关性": 0.10, "易理解性": 0.10}


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def main() -> None:
    ctx = json.loads((ROOT / CTX).read_text(encoding="utf-8"))
    rows = ctx["queries"]
    arms = list(rows[0]["systems"].keys())
    print(f"n={len(rows)} arms={arms} weights={WEIGHTS}")
    for name, path in JUDGES.items():
        p = ROOT / path
        if not p.exists():
            print(f"[{name}] 缺文件")
            continue
        res = {r["query_id"]: r for r in json.loads(p.read_text(encoding="utf-8"))["results"]}
        print(f"\n== {name} ==")
        print("arm".ljust(8) + "".join(d.ljust(8) for d in DIMS) + "U".ljust(8) + "oos")
        for arm in arms:
            vals = [res[q["query_id"]]["scores"][arm] for q in rows
                    if q["query_id"] in res and arm in res[q["query_id"]].get("scores", {})
                    and sum(res[q["query_id"]]["scores"][arm].get(d, 0) for d in DIMS) > 0]
            if not vals:
                print(arm.ljust(8) + "(no scores)")
                continue
            ms = {d: mean([v[d] for v in vals]) for d in DIMS}
            u = sum(ms[d] * WEIGHTS[d] for d in DIMS)
            oos = mean([q["stats"][f"oos_{arm}"] for q in rows if f"oos_{arm}" in q.get("stats", {})])
            print(arm.ljust(8) + "".join(f"{ms[d]:<8.2f}" for d in DIMS) + f"{u:<8.2f}{oos:.3f}")


if __name__ == "__main__":
    main()
