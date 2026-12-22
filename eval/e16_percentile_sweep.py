# -*- coding: utf-8 -*-
"""E16 Q4：分位点模式 floor × min_candidates 扫参（节点级，无 judge）。

对 bge-m3 与 bge-large-zh-v1.5，在 70 条非弃权查询上扫描：
- q ∈ 5..95 step 5；
- floor ∈ {0.0, 0.30}；
- min_candidates ∈ {1, 5, 10, 20}。

回答：
1. 当前分位点模式杀伤力弱是否由 min_candidates 回退 + floor 造成；
2. 哪个配置能让 keep 接近 nominal keep（100−q）且跨模型更一致；
3. 代价：gold recall / 轮数 / 过滤清空题 / 回退 hop 占比。

使用已有逐题 query cache（pvec + search），不调用 LLM / judge / embedding。
输出：eval/outputs/e16_fine/percentile_sweep.json / percentile_sweep.md
"""

from __future__ import annotations

import json
import math
import os
import pickle
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
OUT_JSON = "eval/outputs/e16_fine/percentile_sweep.json"
OUT_MD = "eval/outputs/e16_fine/percentile_sweep.md"

MODELS = [
    ("m3", "BAAI/bge-m3", "eval/outputs/e16_fine/_query_cache.pkl", "comprehensive"),
    ("zh15", "BAAI/bge-large-zh-v1.5", "eval/outputs/e16_fine/_query_cache_zh15.pkl", "comprehensive_zh15"),
]
FLOORS = [0.0, 0.30]
MIN_CANDS = [1, 5, 10, 20]
PCTS = list(range(5, 100, 5))
SEL_Q = [25, 50, 75, 95]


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


def _run(retriever, q: Dict[str, Any], gold: set, floor: float, min_cand: int) -> Dict[str, Any]:
    res = retriever.retrieve(q["text"], purpose=list(q["purposes"]))
    ids = [str(m[0]) for m in res.get("peak_memories") or []]
    hh = res.get("hop_history") or []
    pps = res.get("purpose_pass") or []
    pin = sum(int(p.get("in") or 0) for p in pps)
    pout = sum(int(p.get("out") or 0) for p in pps)
    fallback_hops = sum(1 for p in pps if int(p.get("in") or 0) < min_cand)
    total_hops = len(pps)
    return {
        "ids": ids,
        "n_out": len(ids),
        "rounds": max(0, len(hh) - 1),
        "pass_in": pin,
        "pass_out": pout,
        "keep": (pout / pin) if pin else 1.0,
        "zero_stop": any(int(p.get("out") or 0) == 0 for p in pps),
        "fallback_hops": fallback_hops,
        "total_hops": total_hops,
        "gold_recall": (len(set(ids) & gold) / len(gold)) if gold else None,
    }


def _agg(rows: List[Dict[str, Any]], base_ids: List[Dict[str, Any]]) -> Dict[str, Any]:
    pin = sum(r["pass_in"] for r in rows)
    pout = sum(r["pass_out"] for r in rows)
    changed = sum(1 for r, b in zip(rows, base_ids) if set(r["ids"]) != set(b["ids"]))
    fb_h = sum(r["fallback_hops"] for r in rows)
    tot_h = sum(r["total_hops"] for r in rows)
    return {
        "n_nodes_mean": round(st.mean(r["n_out"] for r in rows), 2),
        "keep_rate": round(pout / pin, 4) if pin else 1.0,
        "keep_mae_to_nominal": None,
        "rounds_mean": round(st.mean(r["rounds"] for r in rows), 3),
        "zero_stop_q": sum(1 for r in rows if r["zero_stop"]),
        "changed_q": changed,
        "fallback_hop_rate": round(fb_h / tot_h, 4) if tot_h else 0.0,
        "fallback_hop_total": fb_h,
        "hops_total": tot_h,
        "gold_recall": round(st.mean(r["gold_recall"] for r in rows if r["gold_recall"] is not None), 4),
    }


def main() -> None:
    _load_dotenv(ROOT / ".env")
    with open(ROOT / QUERIES, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    golds = [_gold_set(q) for q in qs]
    results: Dict[str, Any] = {"meta": {"experiment": "E16/percentile-sweep", "judge": None,
                                        "floors": FLOORS, "min_candidates": MIN_CANDS, "pcts": PCTS},
                               "models": {}}
    t0 = time.time()
    for mkey, model_name, cache_path, vec_key in MODELS:
        os.environ["EMBEDDING_MODEL"] = model_name
        cache = pickle.loads((ROOT / cache_path).read_bytes())
        _, retriever = build_retriever(str(ROOT / GOLD), vector_cache_key=vec_key)
        orig_get = retriever.purpose_model.get_purpose_vector
        orig_search = retriever.vector_store.search
        base_ids = []
        # baseline = 默认 τ=0.30，percentile 关闭
        retriever.purpose_filter_percentile = 0.0
        retriever.purpose_filter_sigma = 0.0
        retriever.purpose_filter_floor = 0.0
        retriever.purpose_filter_threshold = 0.30
        for q in qs:
            qid = str(q["id"])
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            retriever.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            b = _run(retriever, q, _gold_set(q), 0.0, 10)
            base_ids.append({"ids": b["ids"]})

        model_res: Dict[str, Any] = {}
        for floor in FLOORS:
            for mc in MIN_CANDS:
                cfg = f"floor{floor:.2f}_mc{mc}"
                per_q = {}
                for qv in PCTS:
                    rows = []
                    retriever.purpose_filter_percentile = float(qv)
                    retriever.purpose_filter_floor = float(floor)
                    retriever.purpose_filter_min_candidates = int(mc)
                    retriever.purpose_filter_sigma = 0.0
                    retriever.purpose_filter_threshold = 0.30
                    for qi, q in enumerate(qs):
                        qid = str(q["id"])
                        pv = cache[qid]["pvec"]
                        sr = cache[qid]["search"]
                        retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
                        retriever.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
                        rows.append(_run(retriever, q, golds[qi], floor, mc))
                    a = _agg(rows, base_ids)
                    a["keep_mae_to_nominal"] = round(abs(a["keep_rate"] - (1 - qv / 100.0)), 4)
                    per_q[str(qv)] = a
                # summary across qs
                model_res[cfg] = {
                    "floor": floor, "min_candidates": mc,
                    "by_q": per_q,
                    "keep_mae_mean": round(st.mean(per_q[str(q)]["keep_mae_to_nominal"] for q in PCTS), 4),
                    "changed_q_mean": round(st.mean(per_q[str(q)]["changed_q"] for q in PCTS), 1),
                    "fallback_hop_rate_mean": round(st.mean(per_q[str(q)]["fallback_hop_rate"] for q in PCTS), 4),
                    "zero_stop_mean": round(st.mean(per_q[str(q)]["zero_stop_q"] for q in PCTS), 1),
                }
        results["models"][mkey] = {"embedding": model_name, "configs": model_res}
        retriever.purpose_model.get_purpose_vector = orig_get
        retriever.vector_store.search = orig_search
        print(f"[sweep] {mkey} done ({time.time()-t0:.0f}s)", flush=True)

    # cross-model gap per config + q
    cross = {}
    for floor in FLOORS:
        for mc in MIN_CANDS:
            cfg = f"floor{floor:.2f}_mc{mc}"
            keep_gaps = []
            node_gaps = []
            gold_gaps = []
            for qv in PCTS:
                a = results["models"]["m3"]["configs"][cfg]["by_q"][str(qv)]
                b = results["models"]["zh15"]["configs"][cfg]["by_q"][str(qv)]
                keep_gaps.append(abs(a["keep_rate"] - b["keep_rate"]))
                node_gaps.append(abs(a["n_nodes_mean"] - b["n_nodes_mean"]))
                gold_gaps.append(abs(a["gold_recall"] - b["gold_recall"]))
            cross[cfg] = {
                "keep_gap_mean": round(st.mean(keep_gaps), 4),
                "keep_gap_max": round(max(keep_gaps), 4),
                "node_gap_mean": round(st.mean(node_gaps), 2),
                "node_gap_max": round(max(node_gaps), 2),
                "gold_gap_mean": round(st.mean(gold_gaps), 4),
                "gold_gap_max": round(max(gold_gaps), 4),
            }
    results["cross_model"] = cross
    out = ROOT / OUT_JSON
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown
    md = []
    md.append("# E16 分位点模式 floor × min_candidates 扫参（节点级，无 judge）\n")
    md.append("q=5..95 step 5；models: bge-m3 / bge-large-zh-v1.5；n=70 非弃权查询。\n")
    md.append("## 1. 配置总览（q 全网格均值）\n")
    md.append("| 配置 | m3 keep_MAE(对nominal) | zh15 keep_MAE | m3 changed_q均值 | zh15 changed_q均值 | m3 回退hop率 | zh15 回退hop率 | 跨模型keep差均值 | 跨模型节点差均值 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for floor in FLOORS:
        for mc in MIN_CANDS:
            cfg = f"floor{floor:.2f}_mc{mc}"
            m3 = results["models"]["m3"]["configs"][cfg]
            zh = results["models"]["zh15"]["configs"][cfg]
            cr = cross[cfg]
            md.append(f"| {cfg} | {m3['keep_mae_mean']:.4f} | {zh['keep_mae_mean']:.4f} | "
                      f"{m3['changed_q_mean']:.1f} | {zh['changed_q_mean']:.1f} | "
                      f"{m3['fallback_hop_rate_mean']:.3f} | {zh['fallback_hop_rate_mean']:.3f} | "
                      f"{cr['keep_gap_mean']:.4f} | {cr['node_gap_mean']:.2f} |")

    md.append("\n## 2. q ∈ {25,50,75,95} 明细\n")
    for mk, mlabel in [("m3", "bge-m3"), ("zh15", "bge-large-zh-v1.5")]:
        md.append(f"### {mlabel}\n")
        md.append("| 配置 | q | 节点数 | keep | nominal keep | 相对nominal误差 | changed_q | gold | 轮数 | 回退hop率 | 清空题 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for floor in FLOORS:
            for mc in MIN_CANDS:
                cfg = f"floor{floor:.2f}_mc{mc}"
                bq = results["models"][mk]["configs"][cfg]["by_q"]
                for qv in SEL_Q:
                    r = bq[str(qv)]
                    md.append(f"| {cfg} | {qv} | {r['n_nodes_mean']:.2f} | {r['keep_rate']:.3f} | "
                              f"{1-qv/100:.2f} | {r['keep_mae_to_nominal']:.3f} | {r['changed_q']} | "
                              f"{r['gold_recall']:.3f} | {r['rounds_mean']:.2f} | {r['fallback_hop_rate']:.3f} | "
                              f"{r['zero_stop_q']} |")
    md_path = ROOT / OUT_MD
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    # console concise
    print("\n=== 配置总览 ===")
    for floor in FLOORS:
        for mc in MIN_CANDS:
            cfg = f"floor{floor:.2f}_mc{mc}"
            m3 = results["models"]["m3"]["configs"][cfg]
            zh = results["models"]["zh15"]["configs"][cfg]
            cr = cross[cfg]
            print(f"{cfg:16s} keepMAE m3={m3['keep_mae_mean']:.3f} zh={zh['keep_mae_mean']:.3f} "
                  f"changed m3={m3['changed_q_mean']:.0f} zh={zh['changed_q_mean']:.0f} "
                  f"fallback m3={m3['fallback_hop_rate_mean']:.2f} zh={zh['fallback_hop_rate_mean']:.2f} "
                  f"crossKeepGap={cr['keep_gap_mean']:.3f} crossNodeGap={cr['node_gap_mean']:.2f}")
    print("\n=== q=50 对比 ===")
    for floor in FLOORS:
        for mc in MIN_CANDS:
            cfg = f"floor{floor:.2f}_mc{mc}"
            m3 = results["models"]["m3"]["configs"][cfg]["by_q"]["50"]
            zh = results["models"]["zh15"]["configs"][cfg]["by_q"]["50"]
            print(f"{cfg:16s} m3 N={m3['n_nodes_mean']:.1f} keep={m3['keep_rate']:.3f} gold={m3['gold_recall']:.3f} | "
                  f"zh N={zh['n_nodes_mean']:.1f} keep={zh['keep_rate']:.3f} gold={zh['gold_recall']:.3f}")
    print(f"\n[E16-sweep] wrote {out} and {md_path} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
