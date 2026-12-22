# -*- coding: utf-8 -*-
"""E16 fine-grid figures: absolute tau node curve (m3 vs zh15) + percentile keep calibration."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUTDIR = ROOT / "docs/paper/figs"
G3 = ROOT / "eval/outputs/e16_fine/grid_node_stats.json"
GZ = ROOT / "eval/outputs/e16_fine/grid_node_stats_zh15.json"


def draw(lang: str) -> None:
    g3 = json.loads(G3.read_text(encoding="utf-8"))
    gz = json.loads(GZ.read_text(encoding="utf-8"))
    zh = lang == "zh"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)

    # (a) absolute tau
    ax = axes[0]
    for grid, label, color in [(g3, "bge-m3", "#2b6cb0"), (gz, "bge-large-zh-v1.5", "#c53030")]:
        pts = sorted((float(k), v["n_nodes_mean"]) for k, v in grid["abs"].items() if 0.30 <= float(k) <= 0.60)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=2.5, lw=1.6, color=color, label=label)
    for x, c in [(0.30, "#718096"), (0.45, "#a0aec0"), (0.55, "#a0aec0")]:
        ax.axvline(x, ls="--", lw=0.9, color=c, alpha=0.8)
    ax.set_xlabel("绝对阈值 τ" if zh else "absolute threshold τ")
    ax.set_ylabel("平均输出节点数" if zh else "mean output nodes")
    ax.set_title("(a) 绝对 τ：节点数" if zh else "(a) Absolute τ: node count", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # (b) percentile keep calibration
    ax = axes[1]
    for grid, label, color in [(g3, "bge-m3", "#2b6cb0"), (gz, "bge-large-zh-v1.5", "#c53030")]:
        pts = sorted((float(k), v["keep_rate"]) for k, v in grid["pct"].items())
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=2.5, lw=1.6, color=color, label=label)
    qs = list(range(5, 100, 5))
    ax.plot(qs, [1 - q / 100.0 for q in qs], ls="--", lw=1.2, color="#4a5568",
            label="nominal keep = 1 − q/100" if not zh else "名义保留率 1 − q/100")
    ax.set_xlabel("分位点 q（min_candidates=1）" if zh else "percentile q (min_candidates=1)")
    ax.set_ylabel("实际 keep 比例" if zh else "actual keep rate")
    ax.set_title("(b) 分位点模式对齐" if zh else "(b) Percentile keep calibration", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    stem = OUTDIR / ("fig_e16_fine_curve" if zh else "fig_e16_fine_curve_en")
    fig.savefig(str(stem) + ".png", bbox_inches="tight")
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem)


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    draw("zh")
    draw("en")
