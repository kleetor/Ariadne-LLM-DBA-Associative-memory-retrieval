# -*- coding: utf-8 -*-
"""深度扫描 + 污染注入的合并图。

A：U/丰富度/建模度/相关性/易理解性 vs max_hops(1/3/5)
B：clean / +10 同场景 / +10 离场 的 U 与相关性
"""

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "eval/outputs/band_participation"
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

W = {"记忆丰富度": 0.40, "用户建模度": 0.30, "相关性": 0.20, "易理解性": 0.10}
DIMS = list(W)


def U_of(sc):
    return sum(W[k] * sc[k] for k in W)


def load(path):
    d = json.loads((BASE / path).read_text(encoding="utf-8"))
    per = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c:
                per.setdefault(c, []).append(sc)
    return per


def mean_dims(per, conds):
    out = {}
    for c in conds:
        arrq = per["q"][c]
        arrd = per["d"][c]
        out[c] = {d: (statistics.mean(x[d] for x in arrq) + statistics.mean(x[d] for x in arrd)) / 2
                  for d in DIMS}
        out[c]["U"] = (statistics.mean(U_of(x) for x in arrq)
                       + statistics.mean(U_of(x) for x in arrd)) / 2
    return out


depth = {"q": load("judge_depth_qwen.json"), "d": load("judge_depth_deepseek.json")}
contam = {"q": load("judge_contam_qwen.json"), "d": load("judge_contam_deepseek.json")}
dm = mean_dims(depth, ["hop1", "hop3", "hop5"])
cm = mean_dims(contam, ["clean", "+same_scene", "+off_scene"])

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.3, 1]})

# A 深度曲线
hops = [1, 3, 5]
labs = ["hop1", "hop3", "hop5"]
colors = {"记忆丰富度": "#1f6fd1", "用户建模度": "#2a9d8f", "相关性": "#d1495b",
          "易理解性": "#e08a1e", "U": "black"}
for d in DIMS:
    ax.plot(hops, [dm[c][d] for c in labs], "-o", color=colors[d], label=d, ms=5)
ax.plot(hops, [dm[c]["U"] for c in labs], "--^", color="black", lw=2.4, label="加权 U")
ax.set_xticks(hops)
ax.set_xlabel("max_hops（扩散深度）")
ax.set_ylabel("judge 分数")
ax.set_ylim(2.6, 4.9)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, ncol=2)
ax.set_title("A  深度扫描：U 随深度升，相关性/可读性降")

# B 污染柱状
arms = ["clean", "+same_scene", "+off_scene"]
x = range(len(arms))
ax2.bar([i - 0.18 for i in x], [cm[a]["U"] for a in arms], width=0.36,
        color="#2a9d8f", label="加权 U")
ax2.bar([i + 0.18 for i in x], [cm[a]["相关性"] for a in arms], width=0.36,
        color="#d1495b", label="相关性")
for i, a in enumerate(arms):
    ax2.text(i - 0.18, cm[a]["U"] + 0.05, f"{cm[a]['U']:.2f}", ha="center", fontsize=9)
    ax2.text(i + 0.18, cm[a]["相关性"] + 0.05, f"{cm[a]['相关性']:.2f}", ha="center", fontsize=9)
ax2.set_xticks(list(x))
ax2.set_xticklabels(["clean", "+10 同场景", "+10 离场"])
ax2.set_ylim(0, 5.0)
ax2.grid(axis="y", alpha=0.3)
ax2.legend(fontsize=9)
ax2.set_title("B  污染注入：离场内容重罚（off-same U -0.90）")

fig.suptitle("深度与污染：输出量 = 联想深度；离场内容有真实代价", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = BASE / "depth_contam.png"
fig.savefig(out, dpi=160)
print(f"已写 {out}")
print("depth:", {c: round(dm[c]["U"], 2) for c in labs})
print("contam:", {a: (round(cm[a]["U"], 2), round(cm[a]["相关性"], 2)) for a in arms})
