# -*- coding: utf-8 -*-
"""τ 曲线 + τ×δ 组合收益图（judge 层）。

- 面板 A：τ 曲线（δ=0.10，E16 四档）+ 丰富度/相关性/加权 U，标交点与 U≥99% 区间。
- 面板 B：τ×δ 的加权 U 热力（有 judge 的格子才填）：
    δ=0.10：τ=0/.30/.45/.55 取 E16；
    δ=0.05：τ=.30/.45 取本批 4 臂 judge；τ=0/.55 未测，留空。

输出：eval/outputs/band_participation/tau_combined.png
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


def U_of(d):
    return sum(W[k] * d[k] for k in W)


# ---------- E16 τ 曲线（δ=0.10） ----------
e16 = json.loads((ROOT / "eval/outputs/e16/report_2judge.json").read_text(encoding="utf-8"))
ARMS = [("injected_0.00", 0.0), ("injected_0.30", 0.30), ("injected_0.45", 0.45), ("injected_0.55", 0.55)]
JK = ["qwen3.8-flash", "deepseek-v4-flash"]

rich, rel, U = [], [], []
for arm, _ in ARMS:
    ds = [e16["by_judge"][j][arm] for j in JK if arm in e16["by_judge"].get(j, {})]
    rich.append(statistics.mean(x["记忆丰富度"] for x in ds))
    rel.append(statistics.mean(x["相关性"] for x in ds))
    U.append(statistics.mean(U_of(x) for x in ds))
xt = np.array([t for _, t in ARMS])
rich, rel, U = np.array(rich), np.array(rel), np.array(U)

xs = np.linspace(0, 0.55, 551)
fr, fe, fu = np.interp(xs, xt, rich), np.interp(xs, xt, rel), np.interp(xs, xt, U)
diff = fr - fe
cross = None
for i in range(len(xs) - 1):
    if diff[i] * diff[i + 1] < 0:
        t = abs(diff[i]) / (abs(diff[i]) + abs(diff[i + 1]))
        cross = xs[i] + t * (xs[i + 1] - xs[i])
        break
u_max = float(fu.max())
x_max = float(xs[int(np.argmax(fu))])
idx = np.where(fu >= 0.99 * u_max)[0]
lo, hi = float(xs[idx[0]]), float(xs[idx[-1]])

# ---------- 本批 4 臂的 U（δ=.05 / .10，τ=.30/.45） ----------
def arm_u(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    per = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c:
                per.setdefault(c, []).append(U_of(sc))
    return {k: statistics.mean(v) for k, v in per.items()}


jq = arm_u(BASE / "judge_tau_delta_qwen.json")
jd = arm_u(BASE / "judge_tau_delta_deepseek.json")
def our(cond):
    return (jq[cond] + jd[cond]) / 2

# ---------- 组合热力 ----------
TAUS = [0.0, 0.30, 0.45, 0.55]
DELTAS = [0.05, 0.10]
M = np.full((len(TAUS), len(DELTAS)), np.nan)
# δ=0.05 列：本批
M[1, 0] = our("tau0.30_d0.05")
M[2, 0] = our("tau0.45_d0.05")
# δ=0.10 列：E16
for i, (arm, _) in enumerate(ARMS):
    ds = [e16["by_judge"][j][arm] for j in JK if arm in e16["by_judge"].get(j, {})]
    M[i, 1] = statistics.mean(U_of(x) for x in ds)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.45, 1]})

# A
ax.plot(xt, rich, "-o", color="#1f6fd1", lw=2, label="记忆丰富度")
ax.plot(xt, rel, "-s", color="#d1495b", lw=2, label="相关性")
ax.plot(xt, U, "--^", color="#2a9d8f", lw=2, label="加权 U（0.4/0.3/0.2/0.1）")
if cross is not None:
    yc = float(np.interp(cross, xt, rich))
    ax.axvline(cross, color="gray", ls=":", lw=1.2)
    ax.scatter([cross], [yc], color="black", marker="X", s=70, zorder=6)
    ax.annotate(f"折线交点 τ≈{cross:.3f}", (cross, yc), textcoords="offset points",
                xytext=(6, -18), fontsize=9)
ax.axvspan(lo, hi, color="#2a9d8f", alpha=0.12, label=f"U≥99% 区间 [{lo:.2f}, {hi:.2f}]")
ax.axvline(x_max, color="#2a9d8f", ls="-.", lw=1.1)
ax.set_xlabel("τ（目的过滤阈值，δ=0.10）")
ax.set_ylabel("judge 分数（qwen/deepseek 平均）")
ax.set_xlim(-0.01, 0.56)
ax.set_ylim(1.8, 5.0)
ax.grid(alpha=0.3)
ax.legend(fontsize=9, loc="lower left")
ax.set_title("A  τ 曲线：U 单调下降，无内部最优")

# B
masked = np.ma.masked_invalid(M)
cmap = plt.cm.YlGnBu.copy()
cmap.set_bad("white")
im = ax2.imshow(masked, cmap=cmap, aspect="auto", vmin=np.nanmin(M) - 0.05, vmax=np.nanmax(M))
ax2.set_xticks(range(len(DELTAS)))
ax2.set_xticklabels([f"δ={d:.2f}" for d in DELTAS])
ax2.set_yticks(range(len(TAUS)))
ax2.set_yticklabels([f"τ={t:.2f}" for t in TAUS])
for i in range(len(TAUS)):
    for j in range(len(DELTAS)):
        if np.isnan(M[i, j]):
            ax2.text(j, i, "—", ha="center", va="center", color="gray", fontsize=13)
        else:
            ax2.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                     color="black" if M[i, j] < np.nanmax(M) * 0.95 else "white", fontsize=11)
i_best = np.unravel_index(np.nanargmax(M), M.shape)
ax2.scatter([i_best[1]], [i_best[0]], marker="*", s=260, color="#e08a1e", edgecolor="black", zorder=6)
ax2.set_xlabel("δ")
ax2.set_title("B  τ×δ 加权 U（★=已测最高；空白=未测）")
fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

fig.suptitle("目的阈值 τ：单独曲线与 δ 组合的收益面（judge 层）", fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.95])
out = BASE / "tau_combined.png"
fig.savefig(out, dpi=160)
print(f"已写 {out}")
print(f"τ curve: rich={np.round(rich,2)} rel={np.round(rel,2)} U={np.round(U,3)}")
print(f"交点 τ≈{cross:.3f}；U 峰值 τ≈{x_max:.3f}；99% 区间=[{lo:.3f}, {hi:.3f}]")
print("U 热力：\n", np.array2string(M, precision=2, suppress_small=False))
