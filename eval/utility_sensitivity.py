# -*- coding: utf-8 -*-
"""阶梯 U 的权重敏感性与平衡权重 w*。

U(w) = (1-w) × [0.50×丰富度 + 0.375×建模度 + 0.125×易理解性] + w × 相关性
其中 w 是相关性权重；其余三维按基准 0.40:0.30:0.10 的比例分配其余权重。
w=0.20 时即基准 U = 0.40/0.30/0.20/0.10。

输出
----
`eval/outputs/utility_sensitivity.json`：每个对比在 w=0.2/0.3/0.4/0.5 的 ΔU 与 w*。

用法
----
    python -m eval.utility_sensitivity
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.stats_report import load_judge  # noqa: E402

DIMS = ["记忆丰富度", "用户建模度", "相关性", "易理解性"]
WS = [0.2, 0.3, 0.4, 0.5]


def _u(d: Dict[str, float], w: float) -> float:
    rest = 1.0 - w
    return rest * (0.50 * d["记忆丰富度"] + 0.375 * d["用户建模度"]
                   + 0.125 * d["易理解性"]) + w * d["相关性"]


def _wstar(a: Dict[str, float], b: Dict[str, float]) -> Optional[float]:
    """解 U_a(w)=U_b(w)；无交点返回 None。"""
    a0 = 0.50 * a["记忆丰富度"] + 0.375 * a["用户建模度"] + 0.125 * a["易理解性"]
    b0 = 0.50 * b["记忆丰富度"] + 0.375 * b["用户建模度"] + 0.125 * b["易理解性"]
    A = a0 - b0
    B = a["相关性"] - b["相关性"]
    den = A - B
    if abs(den) < 1e-9:
        return None
    w = A / den
    return round(w, 3) if 0.0 <= w <= 1.0 else None


def _from_stats(path: str) -> Dict[str, Dict[str, Dict[str, float]]]:
    with open(ROOT / path, encoding="utf-8") as f:
        data = json.load(f)
    return data.get("dims") or {}


def _from_judges(paths: List[str]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """多 judge 的 dims 均值：{judge: {arm: {dim: mean}}}。"""
    out = {}
    for p in paths:
        model, _, dims, _ = load_judge(p)
        qs = list(dims)
        arms = sorted({a for q in qs for a in dims[q]})
        out[model] = {
            arm: {d: sum(dims[q][arm][d] for q in qs) / len(qs) for d in DIMS}
            for arm in arms
        }
    return out


def _pair_report(dims: Dict[str, Dict[str, Dict[str, float]]],
                 a: str, b: str) -> Dict:
    per_judge = {}
    for judge, arms in dims.items():
        if a not in arms or b not in arms:
            continue
        du = {str(w): round(_u(arms[a], w) - _u(arms[b], w), 3) for w in WS}
        per_judge[judge] = {
            "u_a": round(_u(arms[a], 0.2), 3),
            "u_b": round(_u(arms[b], 0.2), 3),
            "delta_u": du,
            "wstar": _wstar(arms[a], arms[b]),
        }
    return per_judge


def main() -> None:
    cases: List[Tuple[str, str, str, Dict]] = [
        ("E1", "Ariadne", "Graphiti", _from_stats("eval/outputs/e1/stats_e1_v2.json")),
        ("E1", "Ariadne", "Mem0", _from_stats("eval/outputs/e1/stats_e1_v2.json")),
        ("E3", "par_raw", "vector_raw", _from_stats("eval/outputs/e3/stats_e3_v2.json")),
        ("E3", "par_story", "vector_raw", _from_stats("eval/outputs/e3/stats_e3_v2.json")),
        ("E4-purpose", "full", "no_purpose", _from_judges([
            "eval/outputs/e4/judge_e4_purpose_relevance_qwen.json",
            "eval/outputs/e4/judge_e4_purpose_relevance_deepseek.json",
            "eval/outputs/e4/judge_e4_purpose_relevance_gpt.json"])),
        ("E4-purpose", "full", "random_purpose", _from_judges([
            "eval/outputs/e4/judge_e4_purpose_relevance_qwen.json",
            "eval/outputs/e4/judge_e4_purpose_relevance_deepseek.json",
            "eval/outputs/e4/judge_e4_purpose_relevance_gpt.json"])),
        ("E4-structure", "no_jump_axis", "full", _from_judges([
            "eval/outputs/e4/judge_e4_structure_relevance_qwen.json",
            "eval/outputs/e4/judge_e4_structure_relevance_deepseek.json",
            "eval/outputs/e4/judge_e4_structure_relevance_gpt.json"])),
        ("E12b", "par_raw", "vector_raw", _from_stats("eval/outputs/e12b/stats_e3_auto_v2.json")),
        ("E12b", "par_story", "vector_raw", _from_stats("eval/outputs/e12b/stats_e3_auto_v2.json")),
        ("E15c", "par_raw", "vector_raw", _from_stats("eval/outputs/e15c/stats_e3_zh15_v2.json")),
        ("E15c", "par_story", "vector_raw", _from_stats("eval/outputs/e15c/stats_e3_zh15_v2.json")),
    ]

    report = {}
    for exp, a, b, dims in cases:
        report.setdefault(exp, {})[f"{a}-{b}"] = _pair_report(dims, a, b)

    out = ROOT / "eval/outputs/utility_sensitivity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "meta": {"weights": "other dims 0.50/0.375/0.125 of (1-w); w=relevance",
                 "w_grid": WS},
        "results": report,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'对比':42s} {'judge':18s} " + " ".join(f"w={w:.1f}" for w in WS) + "   w*")
    for exp, pairs in report.items():
        for pair, per in pairs.items():
            for judge, v in per.items():
                du = " ".join(f"{v['delta_u'][str(w)]:+.2f}" for w in WS)
                print(f"{exp + ' ' + pair:42s} {judge:18s} {du}   {v['wstar']}")
    print(f"\n[U] wrote {out}")


if __name__ == "__main__":
    main()
