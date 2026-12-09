# -*- coding: utf-8 -*-
"""汇总 τ=0.30 的 δ 四点 judge 曲线（δ=0/0.02/0.05/0.10）。"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "eval/outputs/band_participation"
FILES = {"qwen": BASE / "judge_delta_curve_qwen.json",
         "deepseek": BASE / "judge_delta_curve_deepseek.json"}
CONDS = ["delta0.00", "delta0.02", "delta0.05", "delta0.10"]
NAMES = ["δ=0.00", "δ=0.02", "δ=0.05", "δ=0.10"]
DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]


def t3(sc):
    return (sc["记忆丰富度"] + sc["易理解性"] + sc["用户建模度"]) / 3.0


for jname, p in FILES.items():
    if not p.exists():
        print(f"[{jname}] 缺文件")
        continue
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"[{jname}] 未就绪：{e}")
        continue
    agg = {c: {dim: [] for dim in DIMS} for c in CONDS}
    t3s = {c: [] for c in CONDS}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c in agg:
                for dim in DIMS:
                    agg[c][dim].append(sc.get(dim, 0))
                t3s[c].append(t3(sc))
    print("=" * 88)
    print(f"[{jname}] δ 曲线（τ=0.30）")
    print("=" * 88)
    print(f"{'档位':<10}" + "".join(f"{dim:>10}" for dim in DIMS) + f"{'total3':>9}")
    for c, name in zip(CONDS, NAMES):
        print(f"{name:<10}" + "".join(f"{statistics.mean(agg[c][dim]):>10.2f}" for dim in DIMS)
              + f"{statistics.mean(t3s[c]):>9.2f}")
    print()
