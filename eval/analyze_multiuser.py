# -*- coding: utf-8 -*-
"""汇总多用户 5 维 judge + 程序化 out_of_scope 比例。"""

import json
from pathlib import Path

from eval.judge_multiuser import DIMS

ROOT = Path(__file__).resolve().parent.parent
CTX = "eval/outputs/band_participation/context_multiuser_smoke.json"
JUDGES = {
    "qwen": "eval/outputs/band_participation/judge_multiuser_smoke_qwen_v3.json",
    "deepseek": "eval/outputs/band_participation/judge_multiuser_smoke_deepseek_v3.json",
}


def mean(xs):
    return round(sum(xs) / len(xs), 2) if xs else 0.0


def main() -> None:
    ctx = json.loads((ROOT / CTX).read_text(encoding="utf-8"))
    print(f"n={len(ctx['queries'])}  dims={DIMS}")
    print(f"out_of_scope(full)={mean([q['stats']['oos_full'] for q in ctx['queries']]):.3f}  "
          f"out_of_scope(declared_only)={mean([q['stats']['oos_only'] for q in ctx['queries']]):.3f}")
    for name, path in JUDGES.items():
        p = ROOT / path
        if not p.exists():
            print(f"[{name}] 缺文件 {path}")
            continue
        res = {r["query_id"]: r for r in json.loads(p.read_text(encoding="utf-8"))["results"]}
        print(f"\n== {name} ==")
        header = "arm".ljust(14) + "".join(d.ljust(8) for d in DIMS)
        print(header)
        for arm, label in [("full(A)", "系统A"), ("only(B)", "系统B")]:
            vals = [res[q["query_id"]]["scores"][label] for q in ctx["queries"]
                    if q["query_id"] in res and label in res[q["query_id"]].get("scores", {})
                    and sum(res[q["query_id"]]["scores"][label].get(d, 0) for d in DIMS) > 0]
            print(arm.ljust(14) + "".join(f"{mean([v[d] for v in vals]):<8}" for d in DIMS))


if __name__ == "__main__":
    main()
