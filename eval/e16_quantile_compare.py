# -*- coding: utf-8 -*-
"""E16 补充：逐跳分位点（per-hop percentile）vs 语料级分位点（corpus-level percentile）。

对 bge-m3 / bge-large-zh-v1.5，在 70 条非弃权查询上比较同一 q 的两种分位口径：
- 逐跳（现有分位点模式）：每跳以候选自身余弦分布的 q 分位为阈值（mc=1, floor=.30）；
- 语料级：先算该 query 目的向量与全图 163 个节点余弦的 q 分位作为固定阈值，
  再用该绝对阈值走普通检索（等价于把分位点当成本题固定的绝对 τ）。

指标：节点数、keep、gold recall、轮数、过滤清空题、两口径输出集合 Jaccard。
仅节点级，不调用 judge / 不生成故事；复用 `_query_cache*.pkl`。

输出：eval/outputs/e16_fine/e16_quantile_compare.json / .md
"""

from __future__ import annotations

import json
import os
import pickle
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
OUT_JSON = "eval/outputs/e16_fine/e16_quantile_compare.json"
OUT_MD = "eval/outputs/e16_fine/e16_quantile_compare.md"
QS = [10, 25, 50, 75, 90]
FLOOR = 0.30
MODELS = [
    ("m3", "BAAI/bge-m3", "eval/outputs/e16_fine/_query_cache.pkl",
     "eval/.cache/comprehensive_vectors.pkl", "comprehensive"),
    ("zh15", "BAAI/bge-large-zh-v1.5", "eval/outputs/e16_fine/_query_cache_zh15.pkl",
     "eval/.cache/comprehensive_zh15_vectors.pkl", "comprehensive_zh15"),
]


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


def _metrics(res: Dict[str, Any], gold: set) -> Dict[str, Any]:
    ids = [str(m[0]) for m in res.get("peak_memories") or []]
    hh = res.get("hop_history") or []
    pps = res.get("purpose_pass") or []
    pin = sum(int(p.get("in") or 0) for p in pps)
    pout = sum(int(p.get("out") or 0) for p in pps)
    return {
        "ids": ids,
        "n_out": len(ids),
        "keep": round(pout / pin, 4) if pin else 1.0,
        "rounds": max(0, len(hh) - 1),
        "zero_stop": any(int(p.get("out") or 0) == 0 for p in pps),
        "gold_recall": round(len(set(ids) & gold) / len(gold), 4) if gold else None,
    }


def _jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    golds = [r["gold_recall"] for r in rows if r["gold_recall"] is not None]
    return {
        "n_nodes_mean": round(st.mean(r["n_out"] for r in rows), 2),
        "keep_rate": round(st.mean(r["keep"] for r in rows), 4),
        "gold_recall": round(st.mean(golds), 4) if golds else None,
        "rounds_mean": round(st.mean(r["rounds"] for r in rows), 3),
        "zero_stop_q": sum(1 for r in rows if r["zero_stop"]),
    }


def main() -> None:
    _load_dotenv(ROOT / ".env")
    with open(ROOT / QUERIES, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    golds = [_gold_set(q) for q in qs]
    out: Dict[str, Any] = {
        "meta": {
            "experiment": "E16/quantile-compare",
            "date": "2027-01-01",
            "qs": QS,
            "floor": FLOOR,
            "min_candidates_perhop": 1,
            "design": "per-hop percentile vs corpus-level percentile (fixed per-query threshold = q-th percentile of all-node cosine); node-level only",
        },
        "models": {},
    }
    md = ["# E16 逐跳分位点 vs 语料级分位点（节点级，无 judge）\n",
          f"q={QS}；floor={FLOOR}；逐跳 mc=1；语料级阈值 = 本题目的向量对全图 163 节点余弦的 q 分位。\n"]
    t0 = time.time()

    for mkey, model_name, cache_path, vec_path, vec_key in MODELS:
        os.environ["EMBEDDING_MODEL"] = model_name
        cache = pickle.loads((ROOT / cache_path).read_bytes())
        vecs = pickle.loads((ROOT / vec_path).read_bytes())
        ids = sorted(vecs.keys())
        M = np.asarray([vecs[i] for i in ids], dtype=float)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        _, retriever = build_retriever(str(ROOT / GOLD), vector_cache_key=vec_key)
        retriever.purpose_filter_sigma = 0.0

        by_q: Dict[str, Any] = {}
        for qv in QS:
            perhop_rows, corpus_rows = [], []
            jacs = []
            for qi, q in enumerate(qs):
                qid = str(q["id"])
                pv = cache[qid]["pvec"]
                sr = cache[qid]["search"]
                retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
                retriever.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
                # 逐跳分位点
                retriever.purpose_filter_percentile = float(qv)
                retriever.purpose_filter_floor = float(FLOOR)
                retriever.purpose_filter_min_candidates = 1
                retriever.purpose_filter_threshold = 0.30
                ph = _metrics(retriever.retrieve(str(q["text"]), purpose=list(q["purposes"])), golds[qi])
                # 语料级分位点：本题全图余弦 q 分位作为固定绝对阈值
                pv_arr = np.asarray(pv, dtype=float)
                pv_arr = pv_arr / (np.linalg.norm(pv_arr) + 1e-8)
                cos = M @ pv_arr
                tau_corpus = max(float(np.percentile(cos, qv)), float(FLOOR))
                retriever.purpose_filter_percentile = 0.0
                retriever.purpose_filter_floor = 0.0
                retriever.purpose_filter_min_candidates = 10
                retriever.purpose_filter_threshold = tau_corpus
                co = _metrics(retriever.retrieve(str(q["text"]), purpose=list(q["purposes"])), golds[qi])
                jacs.append(_jacc(set(ph["ids"]), set(co["ids"])))
                perhop_rows.append(ph)
                corpus_rows.append(co)
            by_q[str(qv)] = {
                "perhop": _summary(perhop_rows),
                "corpus": _summary(corpus_rows),
                "same_set_q": sum(1 for r, c in zip(perhop_rows, corpus_rows) if set(r["ids"]) == set(c["ids"])),
                "jaccard_mean": round(st.mean(jacs), 4),
                "jaccard_min": round(min(jacs), 4),
            }
        # 跨模型对照（同 q）
        out["models"][mkey] = {"embedding": model_name, "by_q": by_q}
        print(f"[quantile-compare] {mkey} done ({time.time()-t0:.0f}s)", flush=True)

    # cross-model summary for same q
    cross = {}
    for qv in QS:
        a = out["models"]["m3"]["by_q"][str(qv)]
        b = out["models"]["zh15"]["by_q"][str(qv)]
        cross[str(qv)] = {
            "perhop_keep_gap": round(abs(a["perhop"]["keep_rate"] - b["perhop"]["keep_rate"]), 4),
            "corpus_keep_gap": round(abs(a["corpus"]["keep_rate"] - b["corpus"]["keep_rate"]), 4),
            "perhop_nodes_gap": round(abs(a["perhop"]["n_nodes_mean"] - b["perhop"]["n_nodes_mean"]), 2),
            "corpus_nodes_gap": round(abs(a["corpus"]["n_nodes_mean"] - b["corpus"]["n_nodes_mean"]), 2),
        }
    out["cross_model_same_q"] = cross
    (ROOT / OUT_JSON).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    for mkey, mname in [("m3", "bge-m3"), ("zh15", "bge-large-zh-v1.5")]:
        md.append(f"\n## {mname}\n")
        md.append("| q | 逐跳 节点/keep/gold/轮 | 语料级 节点/keep/gold/轮 | 同集合题 | Jaccard 均值 | 逐跳清空题 | 语料级清空题 |")
        md.append("|---:|---|---|---:|---:|---:|---:|")
        for qv in QS:
            r = out["models"][mkey]["by_q"][str(qv)]
            ph, co = r["perhop"], r["corpus"]
            md.append(f"| {qv} | {ph['n_nodes_mean']:.2f} / {ph['keep_rate']:.3f} / {ph['gold_recall']:.3f} / {ph['rounds_mean']:.2f} | "
                      f"{co['n_nodes_mean']:.2f} / {co['keep_rate']:.3f} / {co['gold_recall']:.3f} / {co['rounds_mean']:.2f} | "
                      f"{r['same_set_q']}/70 | {r['jaccard_mean']:.3f} | {ph['zero_stop_q']} | {co['zero_stop_q']} |")
    md.append("\n## 跨模型（同 q）：keep / 节点数差\n")
    md.append("| q | 逐跳 keep 差 | 语料级 keep 差 | 逐跳节点差 | 语料级节点差 |")
    md.append("|---:|---:|---:|---:|---:|")
    for qv in QS:
        x = cross[str(qv)]
        md.append(f"| {qv} | {x['perhop_keep_gap']:.4f} | {x['corpus_keep_gap']:.4f} | "
                  f"{x['perhop_nodes_gap']:.2f} | {x['corpus_nodes_gap']:.2f} |")
    (ROOT / OUT_MD).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote e16_quantile_compare.json/.md")


if __name__ == "__main__":
    main()
