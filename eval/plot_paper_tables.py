# -*- coding: utf-8 -*-
"""论文表格图表化：fig7 权重矩阵热图、fig8 E1 四维柱状、fig9 E3 四维柱状。

每个图输出两套：
- 中文版（fig*.pdf|png）供中文稿 `PAR-paper-zh.md`；
- 英文版（fig*_en.pdf|png）供 LaTeX 英文稿 `main.tex`（英文稿图表中不得出现中文）。

- fig7_jumpaxis：§4.2 跳转轴权重矩阵（正向/反向双热图，cell 标数值，0=结构性阻断），
  数值全部在图内，替代原表格（信息无损）。
- fig8_e1dims：E1 四维分解（3 系统 × 4 维；柱=3 judge 均值，须须=judge 极差）。
- fig9_e3dims：E3 四维分解（3 臂 × 4 维；同风格）。

输出目录：docs/paper/figs/（LaTeX 经 ../figs/ 引用，中文稿经 figs/ 引用）。
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "docs/paper/figs"

# ---------- 数据（与论文表格一致的已核对数字） ----------
NODES = ["STATUS", "REASON", "ACTION", "THING", "PERSON", "EMOTION"]
RELS = ["CAUSAL", "SCENARIO", "SEQUENCE", "PREFERENCE", "SOCIAL", "ATTRIBUTE",
        "TEMPORAL", "TAXONOMIC"]
WF = np.array([  # 正向
    [0.9, 0.8, 0.7, 0.4, 0.5, 0.3, 0.3, 0.0],
    [1.0, 0.6, 0.8, 0.2, 0.4, 0.3, 0.3, 0.0],
    [0.9, 0.8, 0.9, 0.5, 0.6, 0.4, 0.5, 0.0],
    [0.3, 1.0, 0.4, 0.8, 0.3, 0.7, 0.3, 0.0],
    [0.5, 0.6, 0.5, 0.8, 1.0, 0.7, 0.4, 0.0],
    [0.9, 0.8, 0.6, 0.5, 0.5, 0.4, 0.3, 0.0],
])
WR = np.array([  # 反向
    [1.0, 0.8, 0.0, 0.0, 0.5, 0.3, 0.0, 0.0],
    [0.9, 0.6, 0.0, 0.0, 0.4, 0.3, 0.0, 0.0],
    [0.7, 0.8, 0.6, 0.0, 0.6, 0.4, 0.0, 0.3],
    [0.3, 1.0, 0.4, 0.0, 0.3, 0.7, 0.0, 0.3],
    [0.5, 0.6, 0.5, 0.0, 1.0, 0.7, 0.0, 0.0],
    [1.0, 0.8, 0.0, 0.0, 0.5, 0.4, 0.0, 0.0],
])

# E1 四维（qwen / deepseek / gpt），行=系统
DIMS = ["记忆丰富度", "易理解性", "用户建模度", "相关性"]
DIM_EN = {"记忆丰富度": "Memory richness", "易理解性": "Comprehensibility",
          "用户建模度": "User modeling", "相关性": "Relevance"}
E1 = {
    "Ariadne":  [[4.70, 4.70, 4.73], [4.27, 4.20, 4.11], [4.69, 4.70, 4.49], [3.80, 3.79, 3.26]],
    "Graphiti": [[4.07, 3.93, 4.09], [2.87, 2.86, 3.20], [4.01, 3.50, 3.67], [3.44, 2.96, 3.00]],
    "Mem0":     [[3.31, 3.74, 3.71], [2.47, 3.30, 3.30], [2.86, 3.06, 3.34], [3.21, 2.83, 2.91]],
}
# E3 四维（qwen / deepseek / gpt），行=臂
E3 = {
    "par_story":  [[4.67, 4.53, 4.66], [4.87, 4.79, 4.77], [4.66, 4.50, 4.41], [4.04, 3.36, 3.30]],
    "par_raw":    [[4.89, 4.79, 4.79], [2.84, 3.40, 3.53], [4.41, 4.61, 4.50], [3.74, 3.20, 3.17]],
    "vector_raw": [[3.84, 3.87, 3.59], [2.36, 2.51, 2.69], [2.81, 3.16, 2.83], [2.71, 2.36, 2.44]],
}

TXT = {
    "zh": dict(
        fig7_x="关系类型（列）", fig7_y="出发节点类型（行）",
        fig7_a="(a) 正向", fig7_b="(b) 反向",
        fig7_sup="跳转轴权重矩阵 W（6 类节点 × 8 类关系）：灰底红 0 = 结构性阻断，非“弱权重”",
        ylabel="judge 分数（1–5）",
        e1_title="E1 四维分解：柱 = 三 judge 均值，须须 = judge 极差（Ariadne 全维领先）",
        e1_sup="E1 三系统对照（163 节点图 / 76 查询）：相关性维度优势最小，其余三维差距明显",
        e3_title="E3 四维分解：柱 = 三 judge 均值，须须 = judge 极差（三维升、丰富度微降）",
        e3_sup="E3 三臂对照（同图同组装器 / 70 条查询）：易理解性差距最大（1.55–2.29），"
               "相关性同样为正",
    ),
    "en": dict(
        fig7_x="Relation type (column)", fig7_y="Origin node type (row)",
        fig7_a="(a) Forward", fig7_b="(b) Reverse",
        fig7_sup="Jump-axis weight matrix W (6 node types × 8 relation types): "
                 "a gray cell with a red 0 is a structural block, not a small weight",
        ylabel="Judge score (1–5)",
        e1_title="E1 four-dimensional breakdown\n(bars = three-judge mean, "
                 "whiskers = judge range)",
        e1_sup="E1, three systems (163-node graph / 76 queries): the smallest margin is on "
               "relevance;\nthe other three dimensions separate clearly",
        e3_title="E3 four-dimensional breakdown\n(bars = three-judge mean, "
                 "whiskers = judge range)",
        e3_sup="E3, three arms (same graph and assembler / 70 queries): the largest gap is on "
               "comprehensibility (1.55–2.29);\nrelevance also favors the narrative arm",
    ),
}


def setup_font(lang):
    if lang == "zh":
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def save(fig, name, lang):
    suffix = "" if lang == "zh" else "_en"
    for out in (FIGS / f"{name}{suffix}.pdf", FIGS / f"{name}{suffix}.png"):
        fig.savefig(out, dpi=200 if out.suffix == ".png" else None)
        print(f"已写 {out}")


def fig7(lang="zh"):
    t = TXT[lang]
    setup_font(lang)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.7), gridspec_kw={"wspace": 0.14})
    for ax, M, ttl in zip(axes, [WF, WR], [t["fig7_a"], t["fig7_b"]]):
        masked = np.ma.masked_equal(M, 0.0)
        ax.imshow(masked, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if v == 0.0:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                               facecolor="#e8e8e8", zorder=1))
                    ax.text(j, i, "0", ha="center", va="center", color="#b3392f",
                            fontsize=9, zorder=3)
                else:
                    ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                            color="black" if v < 0.72 else "white", fontsize=9, zorder=3)
        ax.set_xticks(range(len(RELS)))
        ax.set_xticklabels(RELS, rotation=45, ha="right", fontsize=8.5)
        ax.set_yticks(range(len(NODES)))
        ax.set_yticklabels(NODES, fontsize=9)
        ax.set_xlabel(t["fig7_x"], fontsize=9.5, labelpad=6)
        if ttl == t["fig7_a"]:
            ax.set_ylabel(t["fig7_y"], fontsize=9.5)
        ax.set_title(ttl, fontsize=11)
    fig.suptitle(t["fig7_sup"], fontsize=13)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.30, wspace=0.14)
    save(fig, "fig7_jumpaxis", lang)


def grouped_bars(data, name, systems, colors, title, suptitle, lang):
    """4 维 × N 系统分组柱状：柱=3 judge 均值，须须=judge 极差。"""
    t = TXT[lang]
    setup_font(lang)
    dim_labels = DIMS if lang == "zh" else [DIM_EN[d] for d in DIMS]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(DIMS))
    n = len(systems)
    w = 0.24
    for k, (sysname, color) in enumerate(zip(systems, colors)):
        means, lows, highs = [], [], []
        for d in range(len(DIMS)):
            v = data[sysname][d]
            m = float(np.mean(v))
            means.append(m)
            lows.append(m - min(v))
            highs.append(max(v) - m)
        pos = x + (k - (n - 1) / 2) * (w + 0.02)
        ax.bar(pos, means, width=w, color=color, edgecolor="#33333333",
               yerr=[lows, highs], ecolor="#666", capsize=3,
               label=sysname, error_kw={"lw": 1.1})
        for p, m in zip(pos, means):
            ax.text(p, m + 0.16, f"{m:.2f}", ha="center", fontsize=8.3, color="#333")
    ax.set_xticks(x)
    ax.set_xticklabels(dim_labels, fontsize=10.5)
    ax.set_ylabel(t["ylabel"])
    ax.set_ylim(0, 5.35)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9.5, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(title, fontsize=11.5)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.90])
    save(fig, name, lang)


def fig8(lang="zh"):
    t = TXT[lang]
    grouped_bars(
        E1, "fig8_e1dims",
        systems=["Ariadne", "Graphiti", "Mem0"],
        colors=["#2a9d8f", "#7fa8cc", "#d1495b"],
        title=t["e1_title"], suptitle=t["e1_sup"], lang=lang,
    )


def fig9(lang="zh"):
    t = TXT[lang]
    grouped_bars(
        E3, "fig9_e3dims",
        systems=["par_story", "par_raw", "vector_raw"],
        colors=["#2a9d8f", "#e08a1e", "#7fa8cc"],
        title=t["e3_title"], suptitle=t["e3_sup"], lang=lang,
    )


if __name__ == "__main__":
    for lang in ("zh", "en"):
        fig7(lang)
        fig8(lang)
        fig9(lang)
