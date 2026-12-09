# -*- coding: utf-8 -*-
"""τ×δ×U 的 2×4 小多图：每类一个 3D 子图，画 4 条 τ 线（沿 δ）。"""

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
TAUS = [0.0, 0.30, 0.45, 0.55]
DELTAS = [0.0, 0.02, 0.05, 0.10]
TAU_COLORS = {0.0: "#1f6fd1", 0.30: "#2a9d8f", 0.45: "#e08a1e", 0.55: "#d1495b"}
ROWS = {
    0.00: ("judge_fullgrid_tau0.00_qwen.json", "judge_fullgrid_tau0.00_deepseek.json"),
    0.30: ("judge_delta_curve_qwen.json", "judge_delta_curve_deepseek.json"),
    0.45: ("judge_fullgrid_tau0.45_qwen.json", "judge_fullgrid_tau0.45_deepseek.json"),
    0.55: ("judge_fullgrid_tau0.55_qwen.json", "judge_fullgrid_tau0.55_deepseek.json"),
}
CAT_ZH = {"single_fact": "单事实", "preference": "偏好", "multi_hop": "多跳",
          "knowledge_update": "知识更新", "temporal": "时序", "cross_scene": "跨场景",
          "assistant_behavior": "助手行为", "mixed_memory": "混合记忆"}
ORDER = ["single_fact", "preference", "multi_hop", "knowledge_update",
         "temporal", "cross_scene", "assistant_behavior", "mixed_memory"]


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


data = {}
for tau, (fq, fd) in ROWS.items():
    q, ds = load_cells(fq), load_cells(fd)
    for key in set(q) & set(ds):
        u = (q[key][0] + ds[key][0]) / 2
        data.setdefault(q[key][1], {}).setdefault((tau, key[1]), []).append(u)

means = {c: {(t, d): statistics.mean(v) for (t, d), v in cell.items()} for c, cell in data.items()}
cats = [c for c in ORDER if c in means]

fig = plt.figure(figsize=(17, 8.6))
for i, cat in enumerate(cats):
    ax = fig.add_subplot(2, 4, i + 1, projection="3d")
    m = means[cat]
    for tau in TAUS:
        xs = [d for d in DELTAS if (tau, d) in m]
        zs = [m[(tau, d)] for d in xs]
        ax.plot(xs, [tau] * len(xs), zs, "-o", color=TAU_COLORS[tau], lw=1.8, ms=3.5,
                label=f"τ={tau:.2f}")
    bk = max(m, key=m.get)
    ax.scatter([bk[1]], [bk[0]], [m[bk]], marker="*", s=180, color="#ffcc00",
               edgecolor="black", zorder=10)
    ax.set_xlim(-0.005, 0.105)
    ax.set_ylim(-0.05, 0.60)
    ax.set_zlim(3.2, 4.7)
    ax.set_xticks(DELTAS)
    ax.set_yticks(TAUS)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=20, azim=-60)
    ax.set_title(f"{CAT_ZH.get(cat, cat)}  最优 τ={bk[0]:.2f}, δ={bk[1]:.2f}, U={m[bk]:.2f}",
                 fontsize=9)
    if i == 0:
        ax.legend(fontsize=7, loc="upper left")

fig.suptitle("τ×δ×U 分类别 3D 小多图（★=该类最优；z 轴统一 3.2–4.7）", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = BASE / "fullgrid_3d_small.png"
fig.savefig(out, dpi=150)
print(f"已写 {out}")
