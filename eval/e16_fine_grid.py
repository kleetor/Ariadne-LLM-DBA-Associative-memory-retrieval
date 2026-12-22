# -*- coding: utf-8 -*-
"""E16 细粒度 τ 网格（节点级，不调用 judge / StoryRank）。

目标
----
在 70 条非弃权查询、注入目的、无帧的固定协议下，扫描：
1) 绝对阈值 `purpose_filter_threshold` 细网格（0 / 0.30–0.65 步长 0.01 + 当前语料分位点）；
2) 分位点模式 `purpose_filter_percentile`（q=5..95 步长 5，floor / min_candidates 按计划）。

只跑 `retriever.retrieve()`（不生成故事、不判分），输出节点级曲线与梯度：
节点数、过滤通过率、受影响题数、相邻档 Jaccard、轮数/带内轮数、gold recall、输出目的余弦。

用法
----
    python -m eval.e16_fine_grid --limit 3
    python -m eval.e16_fine_grid
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
OUT = "eval/outputs/e16_fine/grid_node_stats.json"
TABLE = "eval/outputs/e16_fine/grid_table.md"

# 当前语料（bge-m3）purpose–node 余弦分位点（论文 §6.8）：p10/25/50/75/90
CORPUS_QUANTILES = [0.436, 0.466, 0.499, 0.533, 0.566]
DEFAULT_PCTS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                55, 60, 65, 70, 75, 80, 85, 90, 95]


def _commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                             capture_output=True, text=True).stdout.strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def default_taus() -> List[float]:
    vals = {0.0}
    vals.update(round(0.30 + 0.01 * i, 3) for i in range(0, 36))  # 0.30..0.65
    vals.update(CORPUS_QUANTILES)
    return sorted(vals)


def _load_queries(path: str, limit: int, include_abstention: bool) -> List[Dict[str, Any]]:
    with open(ROOT / path, encoding="utf-8") as f:
        qs = yaml.safe_load(f)["queries"]
    if not include_abstention:
        qs = [q for q in qs if q.get("category") != "abstention"]
    if limit:
        qs = qs[:limit]
    return qs


def _gold_set(q: Dict[str, Any]) -> set:
    g = q.get("gold_expected") or []
    if isinstance(g, dict):
        out = set()
        for v in g.values():
            if isinstance(v, list):
                out.update(str(x) for x in v)
            elif v is not None:
                out.add(str(v))
        return out
    if isinstance(g, str):
        return {g}
    return {str(x) for x in g}


def _set_abs(retriever, tau: float) -> None:
    retriever.purpose_filter_threshold = float(tau)
    retriever.purpose_filter_percentile = 0.0
    retriever.purpose_filter_sigma = 0.0
    retriever.purpose_filter_floor = 0.0


def _set_pct(retriever, q: float, floor: float, min_candidates: int) -> None:
    retriever.purpose_filter_percentile = float(q)
    retriever.purpose_filter_floor = float(floor)
    retriever.purpose_filter_min_candidates = int(min_candidates)
    retriever.purpose_filter_sigma = 0.0
    retriever.purpose_filter_threshold = 0.30  # min_candidates 回退时的绝对阈值


def _one(retriever, q: Dict[str, Any], gold: set) -> Dict[str, Any]:
    res = retriever.retrieve(q["text"], purpose=list(q["purposes"]))
    ids = [m[0] for m in res.get("peak_memories") or []]
    hh = res.get("hop_history") or []
    rounds = max(0, len(hh) - 1)
    pb = res.get("peak_band") or {}
    pps = res.get("purpose_pass") or []
    pin = sum(int(p.get("in") or 0) for p in pps)
    pout = sum(int(p.get("out") or 0) for p in pps)
    keep = (pout / pin) if pin else 1.0
    zero_stop = any(int(p.get("out") or 0) == 0 for p in pps)
    scores: Dict[str, float] = {}
    for h in hh:
        for c in h.get("candidates") or []:
            cid = c.get("id")
            ps = c.get("purpose_score")
            if cid and ps is not None:
                scores[str(cid)] = float(ps)
    out_scores = [scores[i] for i in ids if i in scores]
    g_rec = (len(gold & set(ids)) / len(gold)) if gold else None
    return {
        "ids": ids,
        "n_out": len(ids),
        "n_candidates": res.get("total_candidates"),
        "rounds": rounds,
        "rounds_in_band": pb.get("rounds_in_band"),
        "band_ratio": pb.get("band_ratio"),
        "pass_in": pin,
        "pass_out": pout,
        "keep_rate": round(keep, 4),
        "zero_stop": bool(zero_stop),
        "gold_recall": g_rec,
        "mean_out_cos": (statistics.mean(out_scores) if out_scores else None),
        "min_out_cos": (min(out_scores) if out_scores else None),
    }


def _mean(vals: List[Optional[float]]) -> Optional[float]:
    v = [float(x) for x in vals if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return (sum(v) / len(v)) if v else None


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _aggregate(level_name: str, qids: List[str], per_q: Dict[str, Dict[str, Any]],
               cur_ids: Dict[str, List[str]],
               base_ids: Dict[str, List[str]], prev_ids: Optional[Dict[str, List[str]]]) -> Dict[str, Any]:
    rows = [per_q[q] for q in qids]
    n_nodes = [r["n_out"] for r in rows]
    changed_base = 0
    changed_prev = 0
    jac_base: List[float] = []
    jac_prev: List[float] = []
    for q in qids:
        cur = set(cur_ids.get(q, []))
        b = set(base_ids.get(q, []))
        jac_base.append(_jaccard(cur, b))
        if cur != b:
            changed_base += 1
        if prev_ids is not None:
            p = set(prev_ids.get(q, []))
            jac_prev.append(_jaccard(cur, p))
            if cur != p:
                changed_prev += 1
    pin = sum(r["pass_in"] for r in rows)
    pout = sum(r["pass_out"] for r in rows)
    return {
        "level": level_name,
        "n_queries": len(rows),
        "n_nodes_mean": round(_mean(n_nodes) or 0.0, 2),
        "n_nodes_median": float(statistics.median(n_nodes)) if n_nodes else 0.0,
        "n_nodes_min": min(n_nodes) if n_nodes else 0,
        "n_nodes_max": max(n_nodes) if n_nodes else 0,
        "keep_rate": round(pout / pin, 4) if pin else 1.0,
        "pass_in": pin,
        "pass_out": pout,
        "changed_q_vs_base": changed_base,
        "changed_q_vs_prev": changed_prev if prev_ids is not None else None,
        "jaccard_vs_base": round(_mean(jac_base) or 0.0, 4),
        "jaccard_vs_prev": round(_mean(jac_prev) or 0.0, 4) if prev_ids is not None else None,
        "rounds_mean": round(_mean([r["rounds"] for r in rows]) or 0.0, 3),
        "rounds_in_band_mean": round(_mean([r["rounds_in_band"] for r in rows]) or 0.0, 3),
        "band_ratio_mean": round(_mean([r["band_ratio"] for r in rows]) or 0.0, 3),
        "zero_stop_q": sum(1 for r in rows if r["zero_stop"]),
        "gold_recall": round(_mean([r["gold_recall"] for r in rows]) or 0.0, 4),
        "mean_out_cos": round(_mean([r["mean_out_cos"] for r in rows]) or 0.0, 4),
        "min_out_cos_mean": round(_mean([r["min_out_cos"] for r in rows]) or 0.0, 4),
    }


def _fmt(v, nd=2):
    if v is None:
        return "—"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 细粒度 τ 节点级网格（不调用 judge）")
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--table", default=TABLE)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--include-abstention", action="store_true")
    ap.add_argument("--vector-cache-key", default="comprehensive")
    ap.add_argument("--taus", nargs="*", type=float, default=None)
    ap.add_argument("--pcts", nargs="*", type=float, default=None)
    ap.add_argument("--floor", type=float, default=0.30, help="分位点模式的 floor（默认 0.30）")
    ap.add_argument("--min-candidates", type=int, default=10)
    ap.add_argument("--skip-pct", action="store_true")
    ap.add_argument("--cache", default=None, help="可选：逐题 pvec/search 缓存 pickle（跨模型复用）")
    args = ap.parse_args()
    taus = sorted(set(args.taus)) if args.taus else default_taus()
    pcts = sorted(set(args.pcts)) if args.pcts else (DEFAULT_PCTS if not args.skip_pct else [])

    _load_dotenv(ROOT / ".env")
    qs = _load_queries(args.queries, args.limit, args.include_abstention)
    qids = [str(q["id"]) for q in qs]
    print(f"[E16-fine] q={len(qs)} taus={len(taus)} pcts={len(pcts)} "
          f"floor={args.floor} min_cand={args.min_candidates} commit={_commit()}", flush=True)

    t0 = time.time()
    _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.vector_cache_key)
    print(f"[E16-fine] retriever ready {time.time()-t0:.1f}s", flush=True)

    # per-mode: per_q[level][qid] = metrics; ids kept separately for diff
    abs_per: Dict[str, Dict[str, Dict[str, Any]]] = {str(t): {} for t in taus}
    pct_per: Dict[str, Dict[str, Dict[str, Any]]] = {str(p): {} for p in pcts}
    pct_ids: Dict[str, Dict[str, List[str]]] = {str(p): {} for p in pcts}
    abs_ids: Dict[str, Dict[str, List[str]]] = {str(t): {} for t in taus}

    orig_get = retriever.purpose_model.get_purpose_vector
    orig_search = retriever.vector_store.search
    cache: Dict[str, Any] = {}
    cache_path = None
    if args.cache:
        cache_path = ROOT / args.cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        if cache_path.exists():
            try:
                cache = pickle.loads(cache_path.read_bytes())
            except Exception:
                cache = {}

    for qi, q in enumerate(qs, 1):
        qid = str(q["id"])
        gold = _gold_set(q)
        # 每个 query 只做 1 次目的向量 + 1 次 query 向量搜索，供所有档位复用
        if qid in cache:
            pvec = cache[qid]["pvec"]
            search_res = cache[qid]["search"]
        else:
            pvec = orig_get(list(q["purposes"]))
            search_res = orig_search(q["text"], k=5)
            if cache_path is not None:
                cache[qid] = {"pvec": pvec, "search": search_res}
                cache_path.write_bytes(pickle.dumps(cache))
        retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pvec: _pv
        retriever.vector_store.search = lambda query, k=5, _res=search_res, **kw: _res

        for tau in taus:
            _set_abs(retriever, tau)
            r = _one(retriever, q, gold)
            abs_ids[str(tau)][qid] = r.pop("ids")
            abs_per[str(tau)][qid] = r

        for pq in pcts:
            _set_pct(retriever, pq, args.floor, args.min_candidates)
            r = _one(retriever, q, gold)
            pct_ids[str(pq)][qid] = r.pop("ids")
            pct_per[str(pq)][qid] = r

        if qi % 5 == 0 or qi == len(qs):
            print(f"[E16-fine] {qi}/{len(qs)} {qid} done ({time.time()-t0:.0f}s)", flush=True)

    retriever.purpose_model.get_purpose_vector = orig_get
    retriever.vector_store.search = orig_search

    # baseline = tau=0
    base_ids = abs_ids.get("0.0") or abs_ids.get("0")
    if base_ids is None:
        # 若用户自定义 taus 不含 0，则用最小 tau 作为 base
        base_key = str(taus[0])
        base_ids = abs_ids[base_key]

    def build_agg(per, ids_map, levels, is_all):
        out = {}
        prev_ids = None
        prev_mean = None
        for lv in levels:
            key = str(lv)
            row = _aggregate(key, qids, per[key], ids_map[key], base_ids, prev_ids)
            row["delta_nodes"] = (round(row["n_nodes_mean"] - prev_mean, 2)
                                  if (prev_mean is not None and is_all) else None)
            out[key] = row
            prev_ids = ids_map[key]
            prev_mean = row["n_nodes_mean"]
        return out

    abs_agg = build_agg(abs_per, abs_ids, taus, False)
    # compute delta vs previous ordered tau (include base)
    prev_mean = None
    prev_ids = None
    for tau in taus:
        key = str(tau)
        row = abs_agg[key]
        row["delta_nodes"] = round(row["n_nodes_mean"] - prev_mean, 2) if prev_mean is not None else None
        prev_ids = abs_ids[key]
        prev_mean = row["n_nodes_mean"]

    pct_agg = build_agg(pct_per, pct_ids, pcts, False)
    prev_mean = None
    for p in pcts:
        key = str(p)
        row = pct_agg[key]
        row["delta_nodes"] = round(row["n_nodes_mean"] - prev_mean, 2) if prev_mean is not None else None
        prev_mean = row["n_nodes_mean"]

    # summary gradient
    def max_drop(agg, levels):
        best = None
        prev = None
        for lv in levels:
            row = agg[str(lv)]
            if prev is not None:
                d = row["n_nodes_mean"] - prev["n_nodes_mean"]
                if best is None or d < best[2]:
                    best = (prev["level"], row["level"], round(d, 2),
                            prev["n_nodes_mean"], row["n_nodes_mean"])
            prev = row
        return best

    meta = {
        "experiment": "E16/fine-grid-node",
        "judge": None,
        "code": _commit(),
        "embedding": os.environ.get("EMBEDDING_MODEL"),
        "queries": args.queries,
        "yaml": args.yaml,
        "taus": taus,
        "pcts": pcts,
        "pct_floor": args.floor,
        "pct_min_candidates": args.min_candidates,
        "n_queries": len(qs),
        "excluded_categories": [] if args.include_abstention else ["abstention"],
    }
    summary = {
        "abs_best_drop": max_drop(abs_agg, taus),
        "pct_best_drop": max_drop(pct_agg, pcts) if pcts else None,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": meta,
        "summary": summary,
        "abs": {str(t): abs_agg[str(t)] for t in taus},
        "pct": {str(p): pct_agg[str(p)] for p in pcts},
        "abs_per_query": {str(t): [{"qid": qid, **abs_per[str(t)][qid]} for qid in qids] for t in taus},
        "pct_per_query": {str(p): [{"qid": qid, **pct_per[str(p)][qid]} for qid in qids] for p in pcts},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown table
    header = (f"# E16 细粒度 τ 节点级曲线（无 judge）\n\n"
              f"- 查询数：{len(qs)}；embedding：{os.environ.get('EMBEDDING_MODEL')}；commit：{_commit()}\n"
              f"- 分位点模式：floor={args.floor}，min_candidates={args.min_candidates}\n"
              f"- 最大单步降幅（绝对 τ）：{summary['abs_best_drop']}\n"
              f"- 最大单步降幅（分位点 q）：{summary['pct_best_drop']}\n")
    abs_lines = [
        "## A. 绝对阈值 τ\n",
        "| τ | 节点数 | Δ节点 | keep率 | 相对τ=0变化题 | 相对上档变化题 | 上档Jaccard | 轮数 | 带内轮 | gold召回 | 过滤清空题 | 输出均余弦 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in taus:
        r = abs_agg[str(t)]
        abs_lines.append("| " + " | ".join([
            f"{t:.3f}", _fmt(r["n_nodes_mean"]), _fmt(r["delta_nodes"], 2),
            f"{r['keep_rate']:.3f}", str(r["changed_q_vs_base"]), str(r["changed_q_vs_prev"]),
            f"{r['jaccard_vs_prev']:.3f}" if r["jaccard_vs_prev"] is not None else "—",
            _fmt(r["rounds_mean"], 2), _fmt(r["rounds_in_band_mean"], 2),
            f"{r['gold_recall']:.3f}", str(r["zero_stop_q"]), f"{r['mean_out_cos']:.3f}",
        ]) + " |")
    pct_lines = []
    if pcts:
        pct_lines = [
            "## B. 分位点模式 q（pct；保留近似 100−q%）\n",
            "| q | 节点数 | Δ节点 | keep率 | 相对τ=0变化题 | 相对上档变化题 | 上档Jaccard | 轮数 | 带内轮 | gold召回 | 过滤清空题 | 输出均余弦 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for p in pcts:
            r = pct_agg[str(p)]
            pct_lines.append("| " + " | ".join([
                f"{p:g}", _fmt(r["n_nodes_mean"]), _fmt(r["delta_nodes"], 2),
                f"{r['keep_rate']:.3f}", str(r["changed_q_vs_base"]), str(r["changed_q_vs_prev"]),
                f"{r['jaccard_vs_prev']:.3f}" if r["jaccard_vs_prev"] is not None else "—",
                _fmt(r["rounds_mean"], 2), _fmt(r["rounds_in_band_mean"], 2),
                f"{r['gold_recall']:.3f}", str(r["zero_stop_q"]), f"{r['mean_out_cos']:.3f}",
            ]) + " |")
    table_path = ROOT / args.table
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text(header + "\n" + "\n".join(abs_lines) + "\n" +
                          ("\n" + "\n".join(pct_lines) + "\n" if pct_lines else ""), encoding="utf-8")

    print("\n===== A. 绝对阈值 τ =====")
    print("\n".join(abs_lines[1:]))
    if pct_lines:
        print("\n===== B. 分位点模式 =====")
        print("\n".join(pct_lines[1:]))
    print(f"\n[E16-fine] wrote {out_path} and {table_path} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
