# -*- coding: utf-8 -*-
"""汇总 τ×δ 4×4 judge 网格并画热力图（加权 U）。

行 = τ ∈ {0, .30, .45, .55}；列 = δ ∈ {0, .02, .05, .10}。
- τ=.30 行复用 judge_delta_curve_*；
- 其余行来自 judge_fullgrid_tau*_*。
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


def U_of(sc):
    return sum(W[k] * sc[k] for k in W)


def load_arms(path):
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
            if c and c.startswith("delta"):
                per.setdefault(float(c.replace("delta", "")), []).append(U_of(sc))
    return {k: statistics.mean(v) for k, v in per.items()}


M = np.full((len(TAUS), len(DELTAS)), np.nan)
for i, tau in enumerate(TAUS):
    fq, fd = ROWS[tau]
    q = load_arms(fq)
    ds = load_arms(fd)
    if not q or not ds:
        print(f"[skip] τ={tau:.2f} 缺 judge 文件")
        continue
    for j, d in enumerate(DELTAS):
        if d in q and d in ds:
            M[i, j] = (q[d] + ds[d]) / 2

fig, ax = plt.subplots(figsize=(8.2, 6))
masked = np.ma.masked_invalid(M)
cmap = plt.cm.YlGnBu.copy()
cmap.set_bad("#eeeeee")
im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=np.nanmin(M) - 0.03, vmax=np.nanmax(M))
for i in range(len(TAUS)):
    for j in range(len(DELTAS)):
        if np.isnan(M[i, j]):
            ax.text(j, i, "—", ha="center", va="center", color="gray", fontsize=13)
        else:
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="black" if M[i, j] < np.nanmax(M) * 0.955 else "white", fontsize=11)
i_best = np.unravel_index(np.nanargmax(M), M.shape)
ax.scatter([i_best[1]], [i_best[0]], marker="*", s=300, color="#e08a1e", edgecolor="black", zorder=6)
ax.set_xticks(range(len(DELTAS)))
ax.set_xticklabels([f"{d:.2f}" for d in DELTAS])
ax.set_yticks(range(len(TAUS)))
ax.set_yticklabels([f"τ={t:.2f}" for t in TAUS])
ax.set_xlabel("δ")
ax.set_ylabel("τ")
ax.set_title("τ×δ 4×4 加权 U（★=最高）")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout()
out = BASE / "fullgrid_u.png"
fig.savefig(out, dpi=160)
print(f"已写 {out}")
print("U 矩阵（行 τ，列 δ）:")
print(np.array2string(M, precision=2))
