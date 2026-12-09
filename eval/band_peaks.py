# -*- coding: utf-8 -*-
"""峰值波数统计：读 `eval/outputs/band_participation/delta_sweep.json`，算各 δ 档位的
局部峰个数、带内保留峰数、带内连续段数，并把 `peaks` 字段写回该 JSON。

不重跑检索；只做轮均分曲线分析。局部峰定义：hop≥1 的 μ 序列中的局部极大（平台算一个峰，
端点按单邻居比较）。

用法：
    python -m eval.band_peaks
"""

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT / "eval/outputs/band_participation/delta_sweep.json"
EPS = 1e-9


def local_peaks(m):
    """返回局部峰 [(start, end, value)]；平台视为一个峰，端点按单邻居比较。"""
    n = len(m)
    if n == 0:
        return []
    peaks = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(m[j + 1] - m[i]) < EPS:
            j += 1
        left = m[i - 1] if i > 0 else None
        right = m[j + 1] if j + 1 < n else None
        left_ok = left is None or m[i] > left + EPS
        right_ok = right is None or m[i] > right + EPS
        if left_ok and right_ok:
            peaks.append((i, j, m[i]))
        i = j + 1
    return peaks


def segments_above(m, thr):
    """μ ≥ thr 的连续段数。"""
    seg, prev = 0, False
    for x in m:
        cur = x >= thr - EPS
        if cur and not prev:
            seg += 1
        prev = cur
    return seg


def _dist(vals):
    c = {}
    for v in vals:
        c[v] = c.get(v, 0) + 1
    return dict(sorted(c.items()))


def main():
    data = json.loads(P.read_text(encoding="utf-8"))
    print("=" * 96)
    print("各 δ 档位的峰值波数（hop≥1 的轮均分序列）")
    print("=" * 96)
    print(f"{'档位':<12}{'局部峰均值':>10}{'分布(峰数:题数)':>28}"
          f"{'带内峰均值':>10}{'带内段均值':>10}{'带比=1题数':>10}")
    for cfg in data["configs"]:
        label = cfg["label"]
        rows = data["per_query"][label]
        raw_counts, kept_counts, segs = [], [], []
        for r in rows:
            m = r["hop_means"]
            if not m:
                continue
            peaks = local_peaks(m)
            raw_counts.append(len(peaks))
            # 用 JSON 里四舍五入后的 hop_means 重算 peak_mean，避免与未舍入值比出 1e-5 误差
            thr = max(m) - r["delta"]
            kept_counts.append(sum(1 for (_, _, v) in peaks if v >= thr - EPS))
            segs.append(segments_above(m, thr))
        d = _dist(raw_counts)
        print(f"{label:<12}{statistics.mean(raw_counts):>10.2f}"
              f"{' '.join(f'{k}:{v}' for k, v in d.items()):>28}"
              f"{statistics.mean(kept_counts):>10.2f}{statistics.mean(segs):>10.2f}"
              f"{cfg['band_ratio_eq_1']:>8}/70")
        cfg["peaks"] = {
            "local_mean": round(statistics.mean(raw_counts), 3),
            "local_dist": d,
            "local_median": statistics.median(raw_counts),
            "in_band_peaks_mean": round(statistics.mean(kept_counts), 3),
            "in_band_segments_mean": round(statistics.mean(segs), 3),
        }

    base = data["configs"][0]
    # 第二峰结构（与 δ 无关，取第一个档位的曲线）：回答“能否在第二峰处截断”
    rows0 = data["per_query"][base["label"]]
    g_first = g_later = multi = second_higher = 0
    gaps, troughs, p1pos, tpos, p2pos = [], [], [], [], []
    for r in rows0:
        m = r["hop_means"]
        if not m:
            continue
        peaks = local_peaks(m)
        gidx = m.index(max(m))
        if peaks and peaks[0][0] <= gidx <= peaks[0][1]:
            g_first += 1
        else:
            g_later += 1
        if len(peaks) >= 2:
            multi += 1
            p1, p2 = peaks[0], peaks[1]
            if p2[2] > p1[2] + EPS:
                second_higher += 1
            gaps.append(p1[2] - p2[2])
            p1pos.append(p1[0] + 1)
            p2pos.append(p2[0] + 1)
            between = m[p1[1] + 1: p2[0]]
            if between:
                tr = min(between)
                troughs.append(p1[2] - tr)
                tpos.append(p1[1] + 1 + between.index(tr) + 1)
    data["second_peak"] = {
        "n": len(rows0),
        "global_is_first": g_first, "global_is_later": g_later,
        "multi_peak_queries": multi, "second_higher": second_higher,
        "gap_mean": round(statistics.mean(gaps), 4),
        "gap_median": round(statistics.median(gaps), 4),
        "gap_min": round(min(gaps), 4), "gap_max": round(max(gaps), 4),
        "trough_gap_mean": round(statistics.mean(troughs), 4),
        "trough_gap_median": round(statistics.median(troughs), 4),
        "p1_pos_mean": round(statistics.mean(p1pos), 2),
        "trough_pos_mean": round(statistics.mean(tpos), 2),
        "p2_pos_mean": round(statistics.mean(p2pos), 2),
    }
    sp = data["second_peak"]
    print()
    print(f"第二峰结构：全局峰在首峰 {g_first}/{sp['n']}、在更后 {g_later}/{sp['n']}；"
          f"多峰 {multi} 条，其中第二峰更高 {second_higher} 条；"
          f"peak1−peak2 中位 {sp['gap_median']}，peak1−谷 中位 {sp['trough_gap_median']}；"
          f"位置 峰1={sp['p1_pos_mean']} 谷={sp['trough_pos_mean']} 峰2={sp['p2_pos_mean']}")

    print()
    print(f"参考档位 {base['label']}：局部峰分布 {base['peaks']['local_dist']}；"
          f"均值 {base['peaks']['local_mean']} / 中位 {base['peaks']['local_median']}")
    P.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已把 peaks 统计写回 {P}")


if __name__ == "__main__":
    main()
