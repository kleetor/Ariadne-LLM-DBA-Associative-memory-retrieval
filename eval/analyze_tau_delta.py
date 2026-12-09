# -*- coding: utf-8 -*-
"""汇总 τ×δ 四臂 judge：按 label_map 还原，出四维均值与成对差值。"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "qwen": "eval/outputs/band_participation/judge_tau_delta_qwen.json",
    "deepseek": "eval/outputs/band_participation/judge_tau_delta_deepseek.json",
}
CONDS = ["tau0.30_d0.10", "tau0.45_d0.10", "tau0.30_d0.05", "tau0.45_d0.05"]
DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]


def total3(s):
    return (s["记忆丰富度"] + s["易理解性"] + s["用户建模度"]) / 3.0


for jname, rel in FILES.items():
    p = ROOT / rel
    if not p.exists():
        print(f"[{jname}] 缺文件 {rel}")
        continue
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[{jname}] 文件未就绪/解析失败：{e}")
        continue
    # cond -> dim -> [values]
    agg = {c: {d: [] for d in DIMS} for c in CONDS}
    agg_t3 = {c: [] for c in CONDS}
    n = 0
    for row in data["results"]:
        lm = row.get("label_map") or {}
        cond2label = {v: k for k, v in lm.items()}
        if not cond2label:
            continue
        n += 1
        for label, sc in row["scores"].items():
            cond = cond2label.get(label)
            if cond not in agg:
                continue
            for d in DIMS:
                agg[cond][d].append(sc.get(d, 0))
            agg_t3[cond].append(total3(sc))

    print("=" * 92)
    print(f"[{jname}] n={n}  τ×δ 四臂")
    print("=" * 92)
    print(f"{'条件':<16}" + "".join(f"{d:>10}" for d in DIMS) + f"{'total3':>9}")
    for c in CONDS:
        means = [statistics.mean(agg[c][d]) for d in DIMS]
        print(f"{c:<16}" + "".join(f"{m:>10.2f}" for m in means)
              + f"{statistics.mean(agg_t3[c]):>9.2f}")

    def delta(a, b, dim):
        return statistics.mean(agg[a][dim]) - statistics.mean(agg[b][dim])

    print("\n  成对差值（左 − 右）")
    pairs = [
        ("δ: τ=.30 .05−.10", "tau0.30_d0.05", "tau0.30_d0.10"),
        ("δ: τ=.45 .05−.10", "tau0.45_d0.05", "tau0.45_d0.10"),
        ("τ: δ=.10 .45−.30", "tau0.45_d0.10", "tau0.30_d0.10"),
        ("τ: δ=.05 .45−.30", "tau0.45_d0.05", "tau0.30_d0.05"),
    ]
    for name, a, b in pairs:
        line = "".join(f"{delta(a,b,d):+10.2f}" for d in DIMS)
        t3 = statistics.mean(agg_t3[a]) - statistics.mean(agg_t3[b])
        print(f"  {name:<18}" + line + f"{t3:+9.2f}")
