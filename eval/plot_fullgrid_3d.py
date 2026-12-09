# -*- coding: utf-8 -*-
"""按题目类型打点的 τ×δ×U 三维收益曲线。

x=δ, y=τ, z=加权 U。每个类别画 4 条线（每个 τ 一条，沿 δ 连接 4 点），
另用粗黑线画全体平均（每 τ 一条）。数据来自 4 行 judge（qwen/deepseek 平均）。

输出：eval/outputs/band_participation/fullgrid_3d.png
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

W = {"记忆丰富度": 0.40, "用户建模度": 0.30, "相关性": 0.20, "易理解性": 0.10}
TAUS = [0.0, 0.30, 0.45, 0.55]
DELTAS = [0.0, 0.02, 0.05, 0.10]
ROWS = {
    0.00: ("judge_fullgrid_tau0.00_qwen.json", "judge_fullgrid_tau0.00_deepseek.json"),
    0.30: ("judge_delta_curve_qwen.json", "judge_delta_curve_deepseek.json"),
    0.45: ("judge_fullgrid_tau0.45_qwen.json", "judge_fullgrid_tau0.45_deepseek.json"),
    0.55: ("judge_fullgrid_tau0.55_qwen.json", "judge_fullgrid_tau0.55_deepseek.json"),
}
CAT_ZH = {"single_fact": "单事实", "preference": "偏好", "multi_hop": "多跳",
          "knowledge_update": "知识更新", "temporal": "时序", "cross_scene": "跨场景",
          "assistant_behavior": "助手行为", "mixed_memory": "混合记忆"}
COLORS = ["#1f6fd1", "#d1495b", "#2a9d8f", "#e08a1e", "#7b5ea7",
          "#8c564b", "#17a398", "#555555"]


def U_of(sc):
    return sum(W[k] * sc[k] for k in W)


def load_cells(path):
    d = json.loads((BASE / path).read_text(encoding="utf-8"))
    out = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        cat = row.get("category", "")
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c and c.startswith("delta"):
                out[(row["query_id"], float(c.replace("delta", "")))] = (U_of(sc), cat)
    return out


# data[(cat)][(tau, delta)] = [U,...]
data = {}
overall = {(t, d): [] for t in TAUS for d in DELTAS}
for tau, (fq, fd) in ROWS.items():
    q = load_cells(fq)
    ds = load_cells(fd)
    for key in set(q) & set(ds):
        u = (q[key][0] + ds[key][0]) / 2
        cat = q[key][1]
        d = key[1]
        data.setdefault(cat, {}).setdefault((tau, d), []).append(u)
        overall[(tau, d)].append(u)

cats = sorted(data)
means = {c: {(t, d): statistics.mean(v) for (t, d), v in data[c].items()} for c in cats}
avg = {k: statistics.mean(v) for k, v in overall.items()}

fig = plt.figure(figsize=(13, 9))
ax = fig.add_subplot(111, projection="3d")

for ci, cat in enumerate(cats):
    color = COLORS[ci % len(COLORS)]
    for tau in TAUS:
        xs = [d for d in DELTAS if (tau, d) in means[cat]]
        zs = [means[cat][(tau, d)] for d in xs]
        ax.plot(xs, [tau] * len(xs), zs, "-o", color=color, alpha=0.55,
                lw=1.2, ms=3.5, label=CAT_ZH.get(cat, cat) if tau == TAUS[0] else None)

# 全体平均：粗黑线
for tau in TAUS:
    xs = DELTAS
    zs = [avg[(tau, d)] for d in xs]
    ax.plot(xs, [tau] * len(xs), zs, "-", color="black", lw=3, alpha=0.85,
            label="全体平均" if tau == TAUS[0] else None)

best = max(avg, key=avg.get)
ax.scatter([best[1]], [best[0]], [avg[best]], marker="*", s=300, color="#ffcc00",
           edgecolor="black", zorder=10)
ax.text(best[1], best[0], avg[best] + 0.04, f"最高 {avg[best]:.2f}", fontsize=9)

ax.set_xlabel("δ")
ax.set_ylabel("τ")
ax.set_zlabel("加权 U")
ax.set_xticks(DELTAS)
ax.set_yticks(TAUS)
ax.set_ylim(-0.05, 0.60)
ax.set_zlim(3.2, 4.65)
ax.view_init(elev=22, azim=-58)
ax.set_title("按题目类型的 τ×δ×U 三维收益曲线（★=全体最高）")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.98), ncol=3)
fig.tight_layout()
out = BASE / "fullgrid_3d.png"
fig.savefig(out, dpi=160)
print(f"已写 {out}")

# 每类最优格与极差
print(f"{'类别':<20}{'最优 τ':>8}{'最优 δ':>8}{'U':>7}{'极差':>7}")
for c in cats:
    m = means[c]
    bk = max(m, key=m.get)
    rng = max(m.values()) - min(m.values())
    print(f"{CAT_ZH.get(c, c):<20}{bk[0]:>8.2f}{bk[1]:>8.2f}{m[bk]:>7.2f}{rng:>7.2f}")
