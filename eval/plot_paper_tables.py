# -*- coding: utf-8 -*-
"""论文表格图表化：fig7 权重矩阵热图、fig8 E1 四维柱状、fig9 E3 四维柱状。

动机：LaTeX 原生表格观感差，把三个大数值表转为图。
- fig7_jumpaxis：§4.2 跳转轴权重矩阵（正向/反向双热图，cell 标数值，0=结构性阻断），
  数值全部在图内，替代原表格（信息无损）。
- fig8_e1dims：E1 四维分解（3 系统 × 4 维；柱=3 judge 均值，须须=judge 极差）。
- fig9_e3dims：E3 四维分解（3 臂 × 4 维；同风格）。
  E1/E3 的 per-judge 精确值表移论文附录，图表达均值与 judge 间范围。

输出：docs/paper/figs/fig7_jumpaxis.pdf|.png、fig8_e1dims.*、fig9_e3dims.*
（LaTeX 经 ../figs/ 引用，中文稿经 figs/ 引用）。
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "docs/paper/figs"
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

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


def save(fig, name):
    for out in (FIGS / f"{name}.pdf", FIGS / f"{name}.png"):
        fig.savefig(out, dpi=200 if out.suffix == ".png" else None)
        print(f"已写 {out}")


def fig7():
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.7), gridspec_kw={"wspace": 0.14})
    for ax, M, ttl in zip(axes, [WF, WR], ["(a) 正向", "(b) 反向"]):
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
        ax.set_xlabel("关系类型（列）", fontsize=9.5, labelpad=6)
        if ttl.endswith("正向"):
            ax.set_ylabel("出发节点类型（行）", fontsize=9.5)
        ax.set_title(ttl, fontsize=11)
    fig.suptitle("跳转轴权重矩阵 W（6 类节点 × 8 类关系）：灰底红 0 = 结构性阻断，非“弱权重”", fontsize=13)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.24, wspace=0.14)
    save(fig, "fig7_jumpaxis")


def grouped_bars(data, name, systems, colors, title, suptitle, ylim=(0, 5.35)):
    """4 维 × N 系统分组柱状：柱=3 judge 均值，须须=judge 极差。"""
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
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
        bars = ax.bar(pos, means, width=w, color=color, edgecolor="#33333333",
                      yerr=[lows, highs], ecolor="#666", capsize=3,
                      label=sysname, error_kw={"lw": 1.1})
        for p, m in zip(pos, means):
            ax.text(p, m + 0.16, f"{m:.2f}", ha="center", fontsize=8.3, color="#333")
    ax.set_xticks(x)
    ax.set_xticklabels(DIMS, fontsize=10.5)
    ax.set_ylabel("judge 分数（1–5）")
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9.5, ncol=n, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.set_title(title, fontsize=12)
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    save(fig, name)


def fig8():
    grouped_bars(
        E1, "fig8_e1dims",
        systems=["Ariadne", "Graphiti", "Mem0"],
        colors=["#2a9d8f", "#7fa8cc", "#d1495b"],
        title="E1 四维分解：柱 = 三 judge 均值，须须 = judge 极差（Ariadne 全维领先）",
        suptitle="E1 三系统对照（163 节点图 / 76 查询）：相关性维度优势最小，其余三维差距明显",
    )


def fig9():
    grouped_bars(
        E3, "fig9_e3dims",
        systems=["par_story", "par_raw", "vector_raw"],
        colors=["#2a9d8f", "#e08a1e", "#7fa8cc"],
        title="E3 四维分解：柱 = 三 judge 均值，须须 = judge 极差（三维升、丰富度微降）",
        suptitle="E3 三臂对照（同图同组装器 / 70 条查询）：易理解性差距最大（1.55–2.29），相关性同样为正",
    )


if __name__ == "__main__":
    fig7()
    fig8()
    fig9()
