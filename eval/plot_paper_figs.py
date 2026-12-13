# -*- coding: utf-8 -*-
"""论文用图：fig5 双旋钮（δ 曲线 + τ 曲线 + τ×δ 热图）、fig6 深度×污染。

每个图输出两套：
- 中文版（fig*.pdf|png）供中文稿 `PAR-paper-zh.md` 使用；
- 英文版（fig*_en.pdf|png）供 LaTeX 英文稿 `main.tex` 使用（英文稿中不得出现中文）。

数据来源：
- 热图：judge_fullgrid_tau*_*.json + judge_delta_curve_*.json（与 plot_fullgrid 同源）；
- δ/τ 曲线：与论文 6.9 表一致的已核对数字（delta_curve/fullgrid/stats_e16 产物）；
- 深度×污染：judge_depth_* / judge_contam_*（与 plot_depth_contam 同源）。

输出目录：docs/paper/figs/（LaTeX 经 ../figs/ 引用，中文稿经 figs/ 引用）。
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
FIGS = ROOT / "docs/paper/figs"

W = {"记忆丰富度": 0.40, "用户建模度": 0.30, "相关性": 0.20, "易理解性": 0.10}
DIM_EN = {"记忆丰富度": "Memory richness", "用户建模度": "User modeling",
          "相关性": "Relevance", "易理解性": "Comprehensibility"}
TAUS = [0.0, 0.30, 0.45, 0.55]
DELTAS = [0.0, 0.02, 0.05, 0.10]
ROWS = {
    0.00: ("judge_fullgrid_tau0.00_qwen.json", "judge_fullgrid_tau0.00_deepseek.json"),
    0.30: ("judge_delta_curve_qwen.json", "judge_delta_curve_deepseek.json"),
    0.45: ("judge_fullgrid_tau0.45_qwen.json", "judge_fullgrid_tau0.45_deepseek.json"),
    0.55: ("judge_fullgrid_tau0.55_qwen.json", "judge_fullgrid_tau0.55_deepseek.json"),
}
# δ 曲线（τ=0.30，70 条；U 为 qwen/ds 双 judge 均值；N/band_ratio 来自 delta_sweep）
D_SWEEP = [
    (0.00, 12.4, 0.38, 3.56),
    (0.02, 21.7, 0.58, 4.24),
    (0.05, 33.1, 0.83, 4.505),
    (0.10, 39.9, 0.99, 4.49),
]
# τ 曲线（E16，δ=0.10；U 双 judge 均值；节点数来自 E16 stats）
T_SWEEP = [
    (0.00, 40.9, 4.36),
    (0.30, 40.9, 4.315),
    (0.45, 30.1, 3.99),
    (0.55, 6.2, 2.865),
]

TXT = {
    "zh": dict(
        nodes="输出节点数",
        x_delta="δ（峰值容忍带宽）",
        x_tau="τ（目的过滤阈值）",
        u_axis="加权 U（双 judge）",
        u="加权 U",
        knee="拐点 δ=0.05\nband_ratio .83",
        title_a="(a) δ 扫描（τ=0.30）：陡升后平台",
        noop="0–0.30 空操作（通过率≈1.0）",
        title_b="(b) τ 扫描（δ=0.10，E16）：平台后单调降",
        title_c="(c) τ×δ 加权 U（★=已测最高）",
        sup="双旋钮：δ（轮级）与 τ（节点级）从同一“默认不筛”起点串联控制输出量",
        x_hops="max_hops（扩散深度）",
        y_judge="judge 分数（双 judge 均值）",
        title_depth="(a) 深度扫描：丰富度/建模度升，相关性/可读性降",
        xticks_contam=["clean", "+10 同场景", "+10 离场"],
        annot="离场 vs 同场景\nΔU = -0.90",
        title_contam="(b) 污染注入：离场内容重罚、同场景受益",
        sup6="深度与污染：单用户图上“深度几乎免费”的原因是图里没有离场内容",
    ),
    "en": dict(
        nodes="Output nodes",
        x_delta="δ (peak-tolerance bandwidth)",
        x_tau="τ (purpose-filter threshold)",
        u_axis="Weighted U (two judges)",
        u="Weighted U",
        knee="knee δ=0.05\nband ratio .83",
        title_a="(a) δ sweep (τ=0.30): rise then plateau",
        noop="0–0.30 no-op (pass rate ≈1.0)",
        title_b="(b) τ sweep (δ=0.10): plateau then decline",
        title_c="(c) τ×δ weighted U (★ = highest)",
        sup="Dual knobs: δ (round level) and τ (node level) control output volume in series",
        x_hops="max_hops (diffusion depth)",
        y_judge="Judge score (mean of two judges)",
        title_depth="(a) Depth scan: richness up, relevance down",
        xticks_contam=["clean", "+10 same-scene", "+10 off-scene"],
        annot="off-scene vs same-scene\nΔU = -0.90",
        title_contam="(b) Contamination: off-scene penalized",
        sup6="Depth and contamination: depth is “almost free” only when the graph has no "
             "off-scene content",
    ),
}


def setup_font(lang):
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def U_of(sc):
    return sum(W[k] * sc[k] for k in W)


def load_arms(path):
    p = BASE / path
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    per = {}
    for row in d["results"]:
        lm = row.get("label_map") or {}
        c2l = {v: k for k, v in lm.items()}
        for label, sc in row["scores"].items():
            c = c2l.get(label)
            if c and c.startswith("delta"):
                per.setdefault(float(c.replace("delta", "")), []).append(U_of(sc))
    return {k: statistics.mean(v) for k, v in per.items()}


def grid_matrix():
    M = np.full((len(TAUS), len(DELTAS)), np.nan)
    for i, tau in enumerate(TAUS):
        fq, fd = ROWS[tau]
        q, ds = load_arms(fq), load_arms(fd)
        if not q or not ds:
            continue
        for j, d in enumerate(DELTAS):
            if d in q and d in ds:
                M[i, j] = (q[d] + ds[d]) / 2
    return M


def save(fig, stem, lang):
    suffix = "" if lang == "zh" else "_en"
    for out in (FIGS / f"{stem}{suffix}.pdf", FIGS / f"{stem}{suffix}.png"):
        fig.savefig(out, dpi=200 if out.suffix == ".png" else None)
        print(f"已写 {out}")


def fig5(lang="zh"):
    t = TXT[lang]
    setup_font(lang)
    fig = plt.figure(figsize=(13.6, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.46)

    # (a) δ 曲线：输出节点数（柱） + U（线，深红统一）
    ax = fig.add_subplot(gs[0])
    ds_ = [x[0] for x in D_SWEEP]
    ns = [x[1] for x in D_SWEEP]
    us = [x[2 + 1] for x in D_SWEEP]
    ax.bar(ds_, ns, width=0.03, color="#bcd4ea", edgecolor="#7fa8cc", label=t["nodes"])
    ax.set_xlabel(t["x_delta"])
    ax.set_ylabel(t["nodes"], color="#5b7fa6")
    ax.set_ylim(0, 55)
    ax.set_xlim(-0.02, 0.115)
    ax2 = ax.twinx()
    ax2.plot(ds_, us, "-o", color="#c0392b", lw=2.4, ms=7, label=t["u"])
    ax2.set_ylabel(t["u_axis"], color="#c0392b")
    ax2.set_ylim(3.2, 4.9)
    ax2.scatter([0.05], [us[2]], marker="*", s=320, color="#e08a1e",
                edgecolor="black", zorder=6)
    ax.annotate(t["knee"], xy=(0.058, 3.9), fontsize=8.5, color="#333")
    ax.grid(alpha=0.25)
    ax.set_title(t["title_a"], fontsize=11)

    # (b) τ 曲线：节点数（柱） + U（线，深红统一）
    ax = fig.add_subplot(gs[1])
    ts = [x[0] for x in T_SWEEP]
    tn = [x[1] for x in T_SWEEP]
    tu = [x[2] for x in T_SWEEP]
    ax.bar(ts, tn, width=0.1, color="#f5cba7", edgecolor="#c98d4e", label=t["nodes"])
    ax.set_xlabel(t["x_tau"])
    ax.set_ylabel(t["nodes"], color="#b07d3f")
    ax.set_ylim(0, 55)
    ax2 = ax.twinx()
    ax2.plot(ts, tu, "-o", color="#c0392b", lw=2.4, ms=7, label=t["u"])
    ax2.set_ylabel(t["u_axis"], color="#c0392b")
    ax2.set_ylim(2.5, 4.9)
    ax.axvspan(0.0, 0.30, alpha=0.10, color="#2a9d8f")
    ax.annotate(t["noop"], xy=(0.02, 46), fontsize=8.5, color="#333")
    ax.grid(alpha=0.25)
    ax.set_title(t["title_b"], fontsize=11)

    # (c) τ×δ 热图
    ax = fig.add_subplot(gs[2])
    M = grid_matrix()
    masked = np.ma.masked_invalid(M)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=np.nanmin(M) - 0.03, vmax=np.nanmax(M))
    for i in range(len(TAUS)):
        for j in range(len(DELTAS)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "—", ha="center", va="center", color="gray", fontsize=12)
            else:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                        color="black" if M[i, j] < np.nanmax(M) * 0.955 else "white", fontsize=10)
    # 白色网格边：区分相邻深色 cell
    ax.set_xticks(np.arange(-0.5, len(DELTAS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TAUS), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    i_best = np.unravel_index(np.nanargmax(M), M.shape)
    ax.scatter([i_best[1] + 0.13], [i_best[0] - 0.13], marker="*", s=300, color="#e08a1e",
               edgecolor="black", zorder=6)
    ax.set_xticks(range(len(DELTAS)))
    ax.set_xticklabels([f"{d:.2f}" for d in DELTAS])
    ax.set_yticks(range(len(TAUS)))
    ax.set_yticklabels([f"{x:.2f}" for x in TAUS])
    ax.set_xlabel("δ")
    ax.set_ylabel("τ")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(t["title_c"], fontsize=11)

    fig.suptitle(t["sup"], fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, "fig5_dual_knob", lang)


def fig6(lang="zh"):
    t = TXT[lang]
    setup_font(lang)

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
            aq, ad = per["q"][c], per["d"][c]
            out[c] = {d: (statistics.mean(x[d] for x in aq) + statistics.mean(x[d] for x in ad)) / 2
                      for d in W}
            out[c]["U"] = (statistics.mean(U_of(x) for x in aq)
                           + statistics.mean(U_of(x) for x in ad)) / 2
        return out

    depth = {"q": load("judge_depth_qwen.json"), "d": load("judge_depth_deepseek.json")}
    contam = {"q": load("judge_contam_qwen.json"), "d": load("judge_contam_deepseek.json")}
    dm = mean_dims(depth, ["hop1", "hop3", "hop5"])
    cm = mean_dims(contam, ["clean", "+same_scene", "+off_scene"])

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
    hops, labs = [1, 3, 5], ["hop1", "hop3", "hop5"]
    colors = {"记忆丰富度": "#1f6fd1", "用户建模度": "#2a9d8f", "相关性": "#d1495b",
              "易理解性": "#e08a1e"}
    for d, color in colors.items():
        label = d if lang == "zh" else DIM_EN[d]
        ax.plot(hops, [dm[c][d] for c in labs], "-o", color=color, lw=1.8, ms=6, label=label)
    ax.plot(hops, [dm[c]["U"] for c in labs], "--^", color="#c0392b", lw=2.4, ms=8,
            label=t["u"])
    ax.set_xticks(hops)
    ax.set_xlabel(t["x_hops"])
    ax.set_ylabel(t["y_judge"])
    ax.set_ylim(2.6, 4.9)
    ax.grid(alpha=0.25)
    ncol = 5 if lang == "zh" else 3
    ax.legend(fontsize=9, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title(t["title_depth"], fontsize=11)

    arms = ["clean", "+same_scene", "+off_scene"]
    x = np.arange(len(arms))
    ax2.bar(x - 0.18, [cm[a]["U"] for a in arms], width=0.36,
            color="#a8d5c5", edgecolor="#2a9d8f", label=t["u"])
    ax2.bar(x + 0.18, [cm[a]["相关性"] for a in arms], width=0.36,
            color="#e6b8bd", edgecolor="#d1495b",
            label="相关性" if lang == "zh" else DIM_EN["相关性"])
    for i, a in enumerate(arms):
        ax2.text(i - 0.18, cm[a]["U"] + 0.07, f"{cm[a]['U']:.2f}", ha="center", fontsize=9.5)
        ax2.text(i + 0.18, cm[a]["相关性"] + 0.07, f"{cm[a]['相关性']:.2f}", ha="center",
                 fontsize=9.5, color="#5a2a33")
    # 离场臂的净效应标注
    ax2.annotate(t["annot"], xy=(2 - 0.18, cm["+off_scene"]["U"]),
                 xytext=(0.95, 2.15), fontsize=8.5, color="#5a2a33",
                 arrowprops=dict(arrowstyle="->", color="#5a2a33", lw=1.2))
    ax2.set_xticks(x)
    ax2.set_xticklabels(t["xticks_contam"], fontsize=9.5)
    ax2.set_ylim(0, 5.2)
    ax2.set_ylabel(t["y_judge"])
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax2.set_title(t["title_contam"], fontsize=11)

    fig.suptitle(t["sup6"], fontsize=13)
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    save(fig, "fig6_depth_contam", lang)


if __name__ == "__main__":
    for lang in ("zh", "en"):
        fig5(lang)
        fig6(lang)
