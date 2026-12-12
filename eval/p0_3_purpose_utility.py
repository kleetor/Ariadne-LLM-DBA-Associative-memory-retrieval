# -*- coding: utf-8 -*-
"""P0-3 路线 2：节点级效用信号 vs 余弦亲和度。

问题：目的通道的节点级信号，是"有没有用"（命中 query 所指内容），还是只是
"像不像"（与 query/目的向量的话题相似度）？

做法（44 条多用户 PICK，跳过 gold 为空的 B 类）：
1. 取候选池 = 每跳候选并集（τ=0、δ=10 放开两条阀门）；
   同时另算"扩展池"= 去掉种子轮（hop0）后的候选，避免 query 余弦因
   "gold 本就是 query 检索出来的"而虚高；
2. 每个候选节点计算：目的余弦、query 余弦；
3. 效用标签 = 是否命中 gold_expected（query 所指内容）；
4. 比较 AUC：目的余弦 / query 余弦 / 目的余弦对 query 余弦回归后的残差；
   残差 AUC 是"超出像不像"的增量信息。

用法：python -m eval.p0_3_purpose_utility
"""

from __future__ import annotations

import json
import os
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from eval.build_multiuser_peakband import PICK  # noqa: E402
from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

GOLD = "data/dba_eval/multiuser_gold.yaml"
QUERIES = "data/dba_eval/multiuser_queries.yaml"
OUT = "eval/outputs/band_participation/p0_3_purpose_utility.json"


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _metrics(ids, vecs, qv, pv, gold):
    qcos, pcos, y = [], [], []
    for cid in ids:
        nv = vecs.get(cid)
        if nv is None:
            continue
        qcos.append(_cos(qv, nv))
        pcos.append(_cos(pv, nv))
        y.append(1 if cid in gold else 0)
    n_pos = sum(y)
    if len(y) < 5 or n_pos == 0 or n_pos == len(y):
        return None
    auc_p = float(roc_auc_score(y, pcos))
    auc_q = float(roc_auc_score(y, qcos))
    slope, intercept = np.polyfit(np.array(qcos), np.array(pcos), 1)
    resid = np.array(pcos) - (slope * np.array(qcos) + intercept)
    auc_r = float(roc_auc_score(y, resid)) if np.std(resid) > 1e-9 else None
    return {"n_cand": len(y), "n_gold": n_pos,
            "auc_purpose": round(auc_p, 3), "auc_query": round(auc_q, 3),
            "auc_resid": None if auc_r is None else round(auc_r, 3)}


def _summary(rows):
    def mean(key):
        vals = [x[key] for x in rows if x[key] is not None]
        return round(statistics.mean(vals), 3) if vals else None

    ps = [x["auc_purpose"] for x in rows]
    qs = [x["auc_query"] for x in rows]
    rs = [x["auc_resid"] for x in rows if x["auc_resid"] is not None]
    try:
        p_val = float(wilcoxon(ps, qs).pvalue)
    except Exception:
        p_val = None
    return {"n": len(rows), "auc_purpose": mean("auc_purpose"),
            "auc_query": mean("auc_query"), "auc_resid": mean("auc_resid"),
            "purpose_gt_query_frac": round(sum(1 for a, b in zip(ps, qs) if a > b) / len(ps), 3),
            "resid_gt_half_frac": (round(sum(1 for x in rs if x > 0.5) / len(rs), 3)
                                   if rs else None),
            "wilcoxon_p": p_val}


def _by_cat(rows):
    out = {}
    for x in rows:
        out.setdefault(x["category"], []).append(x)
    table = []
    for cat, xs in sorted(out.items()):
        mp = round(statistics.mean([x["auc_purpose"] for x in xs]), 3)
        mq = round(statistics.mean([x["auc_query"] for x in xs]), 3)
        rr = [x["auc_resid"] for x in xs if x["auc_resid"] is not None]
        table.append({"category": cat, "n": len(xs), "auc_purpose": mp,
                      "auc_query": mq, "auc_resid": round(statistics.mean(rr), 3) if rr else None})
    return table


def main() -> int:
    _load_dotenv(ROOT / ".env")
    qmap = {q["id"]: q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]}
    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="multiuser")
    r.peak_finder.patience = 99
    r.peak_finder.peak_tolerance = 10.0   # 放开峰值带，候选池≈全轮
    r.purpose_filter_threshold = 0.0      # 放开目的过滤
    vecs = r.vector_store._content_vectors

    rows_all, rows_exp = [], []
    for qid in PICK:
        q = qmap[qid]
        gold = set(q.get("gold_expected") or [])
        if not gold:
            continue
        purposes = list(q.get("purposes") or []) or None
        res = r.retrieve(str(q["text"]), seed_k=5, max_hops=5, purpose=purposes)
        hop = res.get("hop_history") or []
        all_ids, exp_ids, seen = [], [], set()
        for h in hop:
            ids = [c.get("id", "") for c in (h.get("candidates") or [])]
            for cid in ids:
                if cid and cid not in seen:
                    seen.add(cid)
                    all_ids.append(cid)
            if int(h.get("hop", 0)) >= 1:
                exp_ids.extend([i for i in ids if i])
        exp_ids = list(dict.fromkeys(exp_ids))
        qv = r._embed(str(q["text"]))
        pv = r.purpose_model.get_purpose_vector(purposes or [])
        m_all = _metrics(all_ids, vecs, qv, pv, gold)
        m_exp = _metrics(exp_ids, vecs, qv, pv, gold)
        if m_all:
            rows_all.append({"query_id": qid, "category": q.get("category", ""), **m_all})
            print(f"[util] {qid} all n={m_all['n_cand']:>3} gold={m_all['n_gold']:>2} "
                  f"AUC p={m_all['auc_purpose']:.3f} q={m_all['auc_query']:.3f} "
                  f"r={m_all['auc_resid']}", flush=True)
        if m_exp:
            rows_exp.append({"query_id": qid, "category": q.get("category", ""), **m_exp})

    s_all, s_exp = _summary(rows_all), _summary(rows_exp)
    for tag, s in (("全候选池（含种子轮）", s_all), ("扩展池（去种子轮）", s_exp)):
        print(f"\n== 汇总 · {tag} ==")
        print(f"  n={s['n']}  AUC 目的={s['auc_purpose']} query={s['auc_query']} "
              f"残差={s['auc_resid']}")
        print(f"  目的>query 占比={s['purpose_gt_query_frac']}  Wilcoxon p={s['wilcoxon_p']}  "
              f"残差AUC>0.5 占比={s['resid_gt_half_frac']}")

    print("\n== 分类别 · 扩展池（AUC 目的 / query / 残差）==")
    cat_table = _by_cat(rows_exp)
    for x in cat_table:
        print(f"  {x['category']:<18} n={x['n']:<2} "
              f"{x['auc_purpose']} / {x['auc_query']} / {x['auc_resid']}")

    p = ROOT / OUT
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"meta": {"pool": "hop candidates; tau=0, delta=10",
                                      "gold": "gold_expected（query 所指内容）"},
                             "all_candidates": {"summary": s_all,
                                                "by_category": _by_cat(rows_all),
                                                "queries": rows_all},
                             "expanded_only": {"summary": s_exp,
                                               "by_category": cat_table,
                                               "queries": rows_exp}},
                            ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[util] 已写 {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
