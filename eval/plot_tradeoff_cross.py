# -*- coding: utf-8 -*-
"""丰富度 vs 相关性的交点 + 加权 U 区间（折线版，不插值平滑）。

δ 是轮级阈值，节点输出是阶梯；这里只用 4 个实测档位连折线，
并单列“每段节点增量”，说明平均曲线为何看起来平滑。

输出：eval/outputs/band_participation/tradeoff_cross.png
"""

import json
import statistics
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "eval/outputs/band_participation"
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]
W = {"记忆丰富度": 0.40, "用户建模度": 0.30, "相关性": 0.20, "易理解性": 0.10}
CONDS = ["delta0.00", "delta0.02", "delta0.05", "delta0.10"]
XS = np.array([0.0, 0.02, 0.05, 0.10])


def load(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    per = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c in CONDS:
                per.setdefault(c, []).append(sc)
    return {c: {dim: statistics.mean(x[dim] for x in arr) for dim in DIMS} for c, arr in per.items()}


q = load(BASE / "judge_delta_curve_qwen.json")
ds = load(BASE / "judge_delta_curve_deepseek.json")


def avg_dim(dim):
    return np.array([(q[c][dim] + ds[c][dim]) / 2 for c in CONDS])


rich, rel = avg_dim("记忆丰富度"), avg_dim("相关性")
model, easy = avg_dim("用户建模度"), avg_dim("易理解性")
U = W["记忆丰富度"] * rich + W["用户建模度"] * model + W["相关性"] * rel + W["易理解性"] * easy

# 线性插值（折线），仅用于读交点与区间
xs = np.linspace(0.0, 0.10, 401)
fr, fe, fu = np.interp(xs, XS, rich), np.interp(xs, XS, rel), np.interp(xs, XS, U)

diff = fr - fe
cross = None
for i in range(len(xs) - 1):
    if diff[i] * diff[i + 1] < 0:
        t = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
        cross = xs[i] + t * (xs[i + 1] - xs[i])
        break

u_max = float(fu.max())
x_max = float(xs[int(np.argmax(fu))])
thr = 0.99 * u_max
idx = np.where(fu >= thr)[0]
lo, hi = float(xs[idx[0]]), float(xs[idx[-1]])

# 节点阶梯：每段总增量与增长题数
sw = json.loads((BASE / "delta_sweep.json").read_text(encoding="utf-8"))
labs = ["δ=0.0", "δ=0.02", "δ=0.05", "δ=0.1"]
rows = {l: {r["qid"]: r["n_out"] for r in sw["per_query"][l]} for l in labs}
qids = list(rows[labs[0]])
inc_tot, inc_cnt = [], []
for i in range(3):
    tot = cnt = 0
    for qid in qids:
        dlt = rows[labs[i + 1]][qid] - rows[labs[i]][qid]
        if dlt > 0:
            tot += dlt
            cnt += 1
    inc_tot.append(tot)
    inc_cnt.append(cnt)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.6, 1]})

# --- 左：折线收益曲线 ---
ax.plot(XS, rich, "-o", color="#1f6fd1", lw=2, label="记忆丰富度")
ax.plot(XS, rel, "-s", color="#d1495b", lw=2, label="相关性")
ax.plot(XS, U, "--^", color="#2a9d8f", lw=2, label="加权 U（0.4/0.3/0.2/0.1）")
if cross is not None:
    yc = float(np.interp(cross, XS, rich))
    ax.axvline(cross, color="gray", ls=":", lw=1.2)
    ax.scatter([cross], [yc], color="black", marker="X", s=70, zorder=6)
    ax.annotate(f"折线交点 δ≈{cross:.3f}", (cross, yc), textcoords="offset points",
                xytext=(6, -18), fontsize=9)
ax.axvspan(lo, hi, color="#2a9d8f", alpha=0.12, label=f"U≥99% 区间 [{lo:.3f}, {hi:.3f}]")
ax.axvline(x_max, color="#2a9d8f", ls="-.", lw=1.1)
ax.annotate(f"U 峰值 δ≈{x_max:.3f}", (x_max, u_max), textcoords="offset points",
            xytext=(6, 8), fontsize=9, color="#2a9d8f")
ax.set_xlabel("δ（峰值带宽，τ=0.30）")
ax.set_ylabel("judge 分数（qwen/deepseek 平均）")
ax.set_xlim(-0.002, 0.102)
ax.set_ylim(2.8, 4.9)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower right")
ax.set_title("A  折线：丰富度 / 相关性 / 加权 U")

# --- 右：阶梯结构 ---
xlab = ["0→0.02", "0.02→0.05", "0.05→0.10"]
bars = ax2.bar(xlab, inc_tot, color="#8fb8e0", edgecolor="#1f6fd1")
for b, v, c in zip(bars, inc_tot, inc_cnt):
    ax2.text(b.get_x() + b.get_width() / 2, v + 12, f"{v}\n({c}/70 题)", ha="center", fontsize=9)
ax2.set_ylabel("该段总节点增量")
ax2.set_ylim(0, max(inc_tot) * 1.28)
ax2.grid(axis="y", alpha=0.3)
ax2.set_title("B  节点阶梯：每段增量集中在 0.02→0.05")

fig.suptitle("δ 收益是阶梯：平均曲线只是 70 条阶梯的平均", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = BASE / "tradeoff_cross.png"
fig.savefig(out, dpi=160)
print(f"已写 {out}")
print(f"richness={np.round(rich,3)} relevance={np.round(rel,3)} U={np.round(U,3)}")
print(f"折线交点 δ≈{cross:.4f}；U 峰值 δ≈{x_max:.4f}；99% 区间=[{lo:.3f}, {hi:.3f}]")
print(f"每段节点增量={inc_tot}；增长题数={inc_cnt}")
