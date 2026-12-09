# -*- coding: utf-8 -*-
"""画 δ/τ 档位的收益曲线（节点层 + judge 层）。

数据源：
- eval/outputs/band_participation/delta_sweep.json       （τ=0.30 的 δ 扫描，节点层）
- eval/outputs/band_participation/delta_tau_grid.json    （τ×δ 网格，节点层）
- eval/outputs/band_participation/judge_tau_delta_*.json （4 臂 judge）
- eval/outputs/e16/report_2judge.json                    （τ 曲线，δ=0.10）

输出：eval/outputs/band_participation/level_curves.png
"""

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "eval/outputs/band_participation"
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]


def total3(sc):
    return (sc["记忆丰富度"] + sc["易理解性"] + sc["用户建模度"]) / 3.0


# ---------- 1) τ=0.30 的 δ 节点曲线 ----------
sweep = json.loads((BASE / "delta_sweep.json").read_text(encoding="utf-8"))
deltas = [0.0, 0.02, 0.05, 0.10]
labels_d = ["δ=0.0", "δ=0.02", "δ=0.05", "δ=0.1"]
n_out = [next(c for c in sweep["configs"] if c["label"] == l)["n_out"]["mean"] for l in labels_d]
band_r = [next(c for c in sweep["configs"] if c["label"] == l)["band_ratio"]["mean"] for l in labels_d]

# ---------- 2) δ×τ 网格 ----------
grid = json.loads((BASE / "delta_tau_grid.json").read_text(encoding="utf-8"))
taus = [0.30, 0.45, 0.55]
Nmat = np.array([[next(c for c in grid["cells"] if c["tau"] == t and c["delta"] == d)["n_out"]
                  for d in deltas] for t in taus])

# ---------- 3) 四臂 judge ----------
def load_arms(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    agg = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        cond2label = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            cond = cond2label.get(label)
            if cond:
                agg.setdefault(cond, []).append(total3(sc))
    return {k: statistics.mean(v) for k, v in agg.items()}

q = load_arms(BASE / "judge_tau_delta_qwen.json")
ds = load_arms(BASE / "judge_tau_delta_deepseek.json")


def load_delta_arms(path):
    """读 δ 四点曲线文件的 total3，键为 δ 值。"""
    d = json.loads(path.read_text(encoding="utf-8"))
    agg = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        cond2label = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            cond = cond2label.get(label)
            if cond and cond.startswith("delta"):
                agg.setdefault(float(cond.replace("delta", "")), []).append(total3(sc))
    return {k: statistics.mean(v) for k, v in agg.items()}


dq = load_delta_arms(BASE / "judge_delta_curve_qwen.json")
dd = load_delta_arms(BASE / "judge_delta_curve_deepseek.json")

# ---------- 4) E16 τ 曲线（δ=0.10） ----------
e16 = json.loads((ROOT / "eval/outputs/e16/report_2judge.json").read_text(encoding="utf-8"))
arms_tau = [("injected_0.00", 0.0), ("injected_0.30", 0.30), ("injected_0.45", 0.45), ("injected_0.55", 0.55)]
def tau_curve(jkey):
    out = []
    for arm, _ in arms_tau:
        blk = e16["by_judge"].get(jkey, {}).get(arm)
        out.append((blk["记忆丰富度"] + blk["易理解性"] + blk["用户建模度"]) / 3.0 if blk else None)
    return out

# ---------- 画图 ----------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("δ / τ 档位收益曲线（comprehensive，70 条）", fontsize=15)

# A: 节点层 δ 曲线
ax = axes[0, 0]
ax.plot(deltas, n_out, "o-", color="#1f6fd1", label="输出节点 N")
ax.set_xlabel("δ（绝对带宽）")
ax.set_ylabel("输出节点均值", color="#1f6fd1")
ax.tick_params(axis="y", labelcolor="#1f6fd1")
ax.set_xticks(deltas)
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(deltas, band_r, "s--", color="#d1495b", label="band_ratio")
ax2.set_ylabel("band_ratio（输出/候选）", color="#d1495b")
ax2.tick_params(axis="y", labelcolor="#d1495b")
ax.set_title("A  δ 阀门（τ=0.30）：节点数与带比")

# B: judge total3 vs δ（τ=.30 四点 + τ=.45 两点）
ax = axes[0, 1]
x4 = [0.0, 0.02, 0.05, 0.10]
ax.plot(x4, [dq[d] for d in x4], "o-", color="#1f6fd1", label="τ=.30 · qwen")
ax.plot(x4, [dd[d] for d in x4], "s--", color="#2a9d8f", label="τ=.30 · deepseek")
ax.plot([0.05, 0.10], [q["tau0.45_d0.05"], q["tau0.45_d0.10"]], "o:", color="#e08a1e",
        alpha=0.7, label="τ=.45 · qwen")
ax.plot([0.05, 0.10], [ds["tau0.45_d0.05"], ds["tau0.45_d0.10"]], "s:", color="#e08a1e",
        alpha=0.45, label="τ=.45 · deepseek")
ax.set_xlabel("δ")
ax.set_ylabel("judge total3")
ax.set_xticks(x4)
ax.set_ylim(3.3, 4.65)
ax.grid(alpha=0.3)
ax.legend(fontsize=8, ncol=2)
ax.set_title("B  judge total3 vs δ（τ=.30 四点曲线）")

# C: E16 τ 曲线（δ=0.10）
ax = axes[1, 0]
xt = [t for _, t in arms_tau]
for jkey, name, color, style in [("qwen3.8-flash", "qwen", "#1f6fd1", "o-"),
                                 ("deepseek-v4-flash", "deepseek", "#2a9d8f", "s--")]:
    ys = tau_curve(jkey)
    ax.plot(xt, ys, style, color=color, label=name)
ax.set_xlabel("τ（目的过滤阈值）")
ax.set_ylabel("judge total3")
ax.set_xticks(xt)
ax.grid(alpha=0.3)
ax.legend()
ax.set_title("C  judge total3 vs τ（δ=0.10，E16）")

# D: N_out 热力图 τ×δ
ax = axes[1, 1]
im = ax.imshow(Nmat, cmap="YlGnBu", aspect="auto")
ax.set_xticks(range(len(deltas)))
ax.set_xticklabels([f"{d:.2f}" for d in deltas])
ax.set_yticks(range(len(taus)))
ax.set_yticklabels([f"τ={t:.2f}" for t in taus])
for i in range(len(taus)):
    for j in range(len(deltas)):
        ax.text(j, i, f"{Nmat[i, j]:.1f}", ha="center", va="center",
                color="black" if Nmat[i, j] < Nmat.max() * 0.7 else "white")
ax.set_xlabel("δ")
ax.set_title("D  输出节点数网格（τ×δ）")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout(rect=[0, 0, 1, 0.96])
out = BASE / "level_curves.png"
fig.savefig(out, dpi=160)
print(f"已写 {out}")
print(f"A: N={n_out} band={band_r}")
print(f"B: qwen={q} deepseek={ds}")
print(f"D: Nmat=\n{Nmat}")
