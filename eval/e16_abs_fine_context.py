# -*- coding: utf-8 -*-
"""E16 绝对 τ 细网格 6 臂 judge 上下文（0 / 0.45 / 0.466 / 0.499 / 0.533 / 0.55）。

- 0 / 0.45 / 0.55：复用既有 `eval/outputs/e16/context_e16_tau.json` 的 injected 块
  （校验 meta.code / embedding）；- 0.466 / 0.499 / 0.533：用当前检索生成 StoryRank 块；
- 逐题匿名打乱为 系统A..F，可直接交 judge_comprehensive.py。

用法：
    python -m eval.e16_abs_fine_context --limit 2
    python -m eval.e16_abs_fine_context
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pickle
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

QUERIES = "data/dba_eval/comprehensive_queries.yaml"
GOLD = "data/dba_eval/comprehensive_gold.yaml"
SRC_CTX = "eval/outputs/e16/context_e16_tau.json"
QCACHE = "eval/outputs/e16_fine/_query_cache.pkl"
OUT = "eval/outputs/e16_fine/context_e16_abs_fine.json"
TAUS = [0.0, 0.45, 0.466, 0.499, 0.533, 0.55]
REUSE = {0.0: "injected_0.00", 0.45: "injected_0.45", 0.55: "injected_0.55"}
LABELS = ["系统A", "系统B", "系统C", "系统D", "系统E", "系统F"]


def _arm_name(t: float) -> str:
    if t == 0.0:
        return "tau0"
    return f"tau{t:g}"


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 绝对 τ 细网格 6 臂上下文")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    os.environ["EMBEDDING_MODEL"] = "BAAI/bge-m3"
    _load_dotenv(ROOT / ".env")
    with open(ROOT / QUERIES, encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]
    cache = pickle.loads((ROOT / QCACHE).read_bytes())

    src = json.load(open(ROOT / SRC_CTX, encoding="utf-8"))
    src_meta = src.get("meta") or {}
    src_code = src_meta.get("code")
    src_embed = src_meta.get("embedding")
    if str(src_embed) != "BAAI/bge-m3":
        raise RuntimeError(f"base ctx embedding mismatch: {src_embed}")
    src_rows = {str(r["query_id"]): r for r in src["queries"]}

    # 复用块
    arm_keys = [_arm_name(t) for t in TAUS]
    results: Dict[str, Dict[str, Any]] = {a: {} for a in arm_keys}
    for q in qs:
        qid = str(q["id"])
        row = src_rows[qid]
        inv = {lab: arm for arm, lab in (row.get("label_map") or {}).items()}
        for t, arm in REUSE.items():
            found = None
            for lab, blk in (row.get("systems") or {}).items():
                if inv.get(lab) == arm:
                    found = blk
                    break
            if found is None:
                raise RuntimeError(f"reuse arm {arm} missing for {qid}")
            results[_arm_name(t)][qid] = found

    # 新生成 .466/.499/.533
    new_taus = [t for t in TAUS if t not in REUSE]
    lock = threading.Lock()
    t0 = time.time()

    def gen(tv: float) -> None:
        arm = _arm_name(tv)
        _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="comprehensive")
        r.purpose_filter_percentile = 0.0
        r.purpose_filter_floor = 0.0
        r.purpose_filter_sigma = 0.0
        r.purpose_filter_threshold = float(tv)
        for qi, q in enumerate(qs, 1):
            qid = str(q["id"])
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            r.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            r.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            res = r.retrieve_with_story(str(q["text"]), purpose=list(q["purposes"]), with_response=False)
            passes = res.get("purpose_pass") or []
            blk = {
                "story": "\n\n".join(res.get("stories") or []),
                "n_nodes": res.get("path_nodes"),
                "n_candidates": res.get("total_candidates"),
                "purpose": (res.get("purpose") or {}).get("purposes"),
                "filter_in": sum(int(p.get("in") or 0) for p in passes),
                "filter_out": sum(int(p.get("out") or 0) for p in passes),
                "degraded": bool(res.get("story_degraded")),
            }
            with lock:
                results[arm][qid] = blk
            if qi % 10 == 0 or qi == len(qs):
                print(f"[abs] {arm} {qi}/{len(qs)} ({time.time()-t0:.0f}s)", flush=True)

    if len(new_taus) <= 1 or args.workers <= 1:
        for tv in new_taus:
            gen(tv)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, len(new_taus))) as ex:
            list(ex.map(gen, new_taus))

    rows = []
    for q in qs:
        qid = str(q["id"])
        ordered = list(arm_keys)
        random.Random(f"e16abs:{qid}:42").shuffle(ordered)
        label_map = dict(zip(ordered, LABELS))
        systems = {label_map[a]: results[a][qid] for a in ordered}
        rows.append({"query_id": qid, "category": q.get("category", ""), "query": q["text"],
                     "systems": systems, "label_map": label_map})
    payload = {
        "meta": {
            "experiment": "E16/absolute-fine-6arm",
            "embedding": "BAAI/bge-m3",
            "query_set": QUERIES,
            "taus": TAUS,
            "arms": arm_keys,
            "source_ctx": SRC_CTX,
            "source_ctx_code": src_code,
            "source_ctx_embedding": src_embed,
            "code": _git_head(),
            "n_queries": len(qs),
            "design": "injected purposes, no frame; base tau=0/0.45/0.55 reused; 0.466/0.499/0.533 newly generated",
        },
        "queries": rows,
    }
    out = ROOT / args.out
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[abs] wrote {out}")
    for a in arm_keys:
        ns = [int(results[a][str(q['id'])].get("n_nodes") or 0) for q in qs]
        deg = sum(1 for q in qs if results[a][str(q['id'])].get("degraded"))
        print(f"  {a}: mean_nodes={sum(ns)/len(ns):.2f} degraded={deg}")


if __name__ == "__main__":
    main()
