# -*- coding: utf-8 -*-
"""汇总 A′ 深度扫描与 B 污染注入的 judge 结果。"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "eval/outputs/band_participation"
W = {"记忆丰富度": 0.40, "用户建模度": 0.30, "相关性": 0.20, "易理解性": 0.10}
DIMS = list(W)


def U_of(sc):
    return sum(W[k] * sc[k] for k in W)


def load(path, cond_prefix=None):
    p = BASE / path
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    per = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c:
                per.setdefault(c, []).append((U_of(sc), sc))
    return {k: v for k, v in per.items()}


def report(name, files, order):
    q = load(files[0])
    ds = load(files[1])
    if not q or not ds:
        print(f"[{name}] 缺文件，跳过")
        return
    print("=" * 84)
    print(f"[{name}]")
    print("=" * 84)
    print(f"{'条件':<14}" + "".join(f"{d:>10}" for d in DIMS) + f"{'U':>8}")
    means = {}
    for c in order:
        if c not in q or c not in ds:
            continue
        uq = [x[0] for x in q[c]]
        ud = [x[0] for x in ds[c]]
        u = (statistics.mean(uq) + statistics.mean(ud)) / 2
        dims = {d: (statistics.mean(x[1][d] for x in q[c])
                    + statistics.mean(x[1][d] for x in ds[c])) / 2 for d in DIMS}
        means[c] = (u, dims)
        print(f"{c:<14}" + "".join(f"{dims[d]:>10.2f}" for d in DIMS) + f"{u:>8.2f}")

    print("\n  成对差值（左 − 右）")
    pairs = []
    if name == "depth":
        pairs = [("hop3−hop1", "hop3", "hop1"), ("hop5−hop3", "hop5", "hop3"),
                 ("hop5−hop1", "hop5", "hop1")]
    else:
        pairs = [("same−clean", "+same_scene", "clean"),
                 ("off−same", "+off_scene", "+same_scene"),
                 ("off−clean", "+off_scene", "clean")]
    for label, a, b in pairs:
        if a not in means or b not in means:
            continue
        line = "".join(f"{means[a][1][d] - means[b][1][d]:+10.2f}" for d in DIMS)
        print(f"  {label:<12}" + line + f"{means[a][0] - means[b][0]:+8.2f}")


report("depth", ("judge_depth_qwen.json", "judge_depth_deepseek.json"), ["hop1", "hop3", "hop5"])
print()
report("contam", ("judge_contam_qwen.json", "judge_contam_deepseek.json"),
       ["clean", "+same_scene", "+off_scene"])
