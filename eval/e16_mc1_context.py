# -*- coding: utf-8 -*-
"""E16 mc=1 judge 阶段：生成 4 臂上下文（base / pct25 / pct50 / pct75）。

- base：复用既有 E16 context 的 injected_0.30 块（τ=0.30、分位点关闭；m3 上为空操作）；
- pct25 / pct50 / pct75：purpose_filter_percentile = 25/50/75，floor=0.30，
  min_candidates=1（按 Q4 扫参结论，不做逐跳回退）。

每个 query 逐题匿名打乱为 系统A..D，输出可直接交 judge_comprehensive.py。

用法：
    python -m eval.e16_mc1_context --limit 2
    python -m eval.e16_mc1_context
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pickle  # noqa: E402
import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
BASE_CTX = "eval/outputs/e16/context_e16_tau.json"
QCACHE = "eval/outputs/e16_fine/_query_cache.pkl"
OUT = "eval/outputs/e16_fine/context_e16_mc1.json"
OUT_ZH = "eval/outputs/e16_fine/context_e16_mc1_zh15.json"
QCACHE_ZH = "eval/outputs/e16_fine/_query_cache_zh15.pkl"


def _run_story(retriever, q: Dict[str, Any]) -> Dict[str, Any]:
    res = retriever.retrieve_with_story(str(q["text"]), purpose=list(q["purposes"]), with_response=False)
    story = "\n\n".join(res.get("stories") or [])
    passes = res.get("purpose_pass") or []
    return {
        "story": story,
        "n_nodes": res.get("path_nodes"),
        "n_candidates": res.get("total_candidates"),
        "purpose": (res.get("purpose") or {}).get("purposes"),
        "filter_in": sum(int(p.get("in") or 0) for p in passes),
        "filter_out": sum(int(p.get("out") or 0) for p in passes),
        "degraded": bool(res.get("story_degraded")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 mc=1 四臂上下文生成")
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--base-ctx", default=BASE_CTX)
    ap.add_argument("--cache", default=QCACHE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--vector-cache-key", default="comprehensive")
    ap.add_argument("--model", default=os.environ.get("EMBEDDING_MODEL") or "BAAI/bge-m3")
    ap.add_argument("--floor", type=float, default=0.30)
    ap.add_argument("--min-candidates", type=int, default=1)
    ap.add_argument("--pcts", nargs="*", type=int, default=[25, 50, 75])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--regen-base", action="store_true", help="base 也现场生成（换 embedding 时不复用 m3 base）")
    args = ap.parse_args()
    os.environ["EMBEDDING_MODEL"] = args.model

    _load_dotenv(ROOT / ".env")
    with open(ROOT / args.queries, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]
    cache = pickle.loads((ROOT / args.cache).read_bytes())

    # base：从既有 E16 context 中取 injected_0.30 块（--regen-base 时现场生成）
    base_blocks: Dict[str, Any] = {}
    if not args.regen_base:
        base_ctx = json.load(open(ROOT / args.base_ctx, encoding="utf-8"))
        base_rows = {str(r["query_id"]): r for r in base_ctx.get("queries") or []}
        for q in qs:
            qid = str(q["id"])
            row = base_rows[qid]
            inv = {lab: arm for arm, lab in (row.get("label_map") or {}).items()}
            found = None
            for lab, blk in (row.get("systems") or {}).items():
                if inv.get(lab) == "injected_0.30":
                    found = blk
                    break
            if found is None:
                raise RuntimeError(f"base ctx missing injected_0.30 for {qid}")
            base_blocks[qid] = found

    arm_keys = ["base"] + [f"pct{p}" for p in args.pcts]
    arm_results: Dict[str, Dict[str, Any]] = {a: {} for a in arm_keys}
    lock = threading.Lock()
    t0 = time.time()
    if not args.regen_base:
        for q in qs:
            arm_results["base"][str(q["id"])] = base_blocks[str(q["id"])]

    def gen_arm(arm: str, pct) -> None:
        _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.vector_cache_key)
        orig_get = retriever.purpose_model.get_purpose_vector
        orig_search = retriever.vector_store.search
        if pct is None:
            retriever.purpose_filter_percentile = 0.0
            retriever.purpose_filter_floor = 0.0
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = 0.30
        else:
            retriever.purpose_filter_percentile = float(pct)
            retriever.purpose_filter_floor = float(args.floor)
            retriever.purpose_filter_min_candidates = int(args.min_candidates)
            retriever.purpose_filter_sigma = 0.0
            retriever.purpose_filter_threshold = 0.30
        for qi, q in enumerate(qs, 1):
            qid = str(q["id"])
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            retriever.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            retriever.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            blk = _run_story(retriever, q)
            with lock:
                arm_results[arm][qid] = blk
            if qi % 10 == 0 or qi == len(qs):
                print(f"[mc1] {arm} {qi}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)
        retriever.purpose_model.get_purpose_vector = orig_get
        retriever.vector_store.search = orig_search

    todo = [(f"pct{p}", p) for p in args.pcts]
    if args.regen_base:
        todo.insert(0, ("base", None))
    if len(todo) <= 1 or args.workers <= 1:
        for arm, p in todo:
            gen_arm(arm, p)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(todo))) as ex:
            list(ex.map(lambda ap: gen_arm(*ap), todo))

    rows = []
    for q in qs:
        qid = str(q["id"])
        blocks = {a: arm_results[a][qid] for a in arm_keys}
        ordered = list(arm_keys)
        random.Random(f"e16mc1:{qid}:42").shuffle(ordered)
        labels = [f"系统{chr(ord('A') + i)}" for i in range(len(ordered))]
        label_map = dict(zip(ordered, labels))
        systems = {label_map[a]: blocks[a] for a in ordered}
        rows.append({
            "query_id": qid,
            "category": q.get("category", ""),
            "query": q["text"],
            "systems": systems,
            "label_map": label_map,
        })
    payload = {
        "meta": {
            "experiment": "E16/mc1-judge-context",
            "embedding": args.model,
            "query_set": args.queries,
            "yaml": args.yaml,
            "arms": arm_keys,
            "pcts": args.pcts,
            "floor": args.floor,
            "min_candidates": args.min_candidates,
            "base_ctx": args.base_ctx,
            "n_queries": len(qs),
            "design": "base=injected tau=0.30 pct off; pct arms=per-hop percentile q with min_candidates=1",
        },
        "queries": rows,
    }
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # 统计
    print(f"[mc1] wrote {out_path}")
    for a in arm_keys:
        ns = [int(arm_results[a][str(q['id'])].get("n_nodes") or 0) for q in qs]
        deg = sum(1 for q in qs if arm_results[a][str(q['id'])].get("degraded"))
        print(f"  {a}: mean_nodes={sum(ns)/max(len(ns),1):.2f} degraded={deg}")


if __name__ == "__main__":
    main()
