# -*- coding: utf-8 -*-
"""E16 mc=1 稳定性检查（E7 式）：检索 3 次 + 生成层抽样 3 次。

- 检索层：70 题 × 3 次，比较节点集合 Jaccard（预期 1.000）；
- 生成层：前 10 题 × 3 次，比较 StoryRank 文本字符相似度与节点数极差；
- 臂：base / pct25 / pct50（mc=1, floor=.30, m3）。

输出：eval/outputs/e16_fine/stability_e16_mc1.json / .md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import json
import os
import pickle
import statistics as st
import sys
import threading
import time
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
CACHE = "eval/outputs/e16_fine/_query_cache.pkl"
OUT = "eval/outputs/e16_fine/stability_e16_mc1.json"
ARMS = [("base", None), ("pct25", 25), ("pct50", 50)]


def _jacc(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def _set_arm(r, pct) -> None:
    if pct is None:
        r.purpose_filter_percentile = 0.0
        r.purpose_filter_floor = 0.0
        r.purpose_filter_sigma = 0.0
        r.purpose_filter_threshold = 0.30
    else:
        r.purpose_filter_percentile = float(pct)
        r.purpose_filter_floor = 0.30
        r.purpose_filter_min_candidates = 1
        r.purpose_filter_sigma = 0.0
        r.purpose_filter_threshold = 0.30


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 mc=1 稳定性")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gen-n", type=int, default=10)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    _load_dotenv(ROOT / ".env")
    qs = [q for q in yaml.safe_load(open(ROOT / QUERIES, encoding="utf-8"))["queries"]
          if q.get("category") != "abstention"]
    cache = pickle.loads((ROOT / CACHE).read_bytes())
    out: Dict[str, Any] = {"meta": {"experiment": "E16/mc1-stability", "reps": args.reps,
                                    "gen_n": args.gen_n, "embedding": "BAAI/bge-m3"},
                           "retrieval": {}, "generation": {}}
    t0 = time.time()

    # 1) 检索层稳定性
    _, r = build_retriever(str(ROOT / GOLD), vector_cache_key="comprehensive")
    for arm, pct in ARMS:
        _set_arm(r, pct)
        jaccs = []
        exact = 0
        for q in qs:
            qid = str(q["id"])
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            r.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            r.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            sets = []
            for _ in range(args.reps):
                res = r.retrieve(str(q["text"]), purpose=list(q["purposes"]))
                sets.append({m for m, _ in (res.get("peak_memories") or [])})
            if all(s == sets[0] for s in sets):
                exact += 1
            for i in range(1, len(sets)):
                jaccs.append(_jacc(sets[0], sets[i]))
        out["retrieval"][arm] = {
            "n_queries": len(qs), "reps": args.reps,
            "exact_same_queries": exact,
            "jaccard_mean": round(st.mean(jaccs), 4) if jaccs else 1.0,
            "jaccard_min": round(min(jaccs), 4) if jaccs else 1.0,
        }
        print(f"[stab] retrieval {arm}: exact {exact}/{len(qs)} jaccard={out['retrieval'][arm]['jaccard_mean']}", flush=True)

    # 2) 生成层稳定性（前 gen_n 题，臂并行）
    sample = qs[:args.gen_n]
    gen_res: Dict[str, Dict[str, Any]] = {a: {} for a, _ in ARMS}
    lock = threading.Lock()

    def gen(arm: str, pct) -> None:
        _, rr = build_retriever(str(ROOT / GOLD), vector_cache_key="comprehensive")
        _set_arm(rr, pct)
        for q in sample:
            qid = str(q["id"])
            pv = cache[qid]["pvec"]
            sr = cache[qid]["search"]
            rr.purpose_model.get_purpose_vector = lambda purposes, _pv=pv: _pv
            rr.vector_store.search = lambda query, k=5, _res=sr, **kw: _res
            stories, ns, deg = [], [], 0
            for _ in range(args.reps):
                res = rr.retrieve_with_story(str(q["text"]), purpose=list(q["purposes"]),
                                             with_response=False)
                stories.append("\n\n".join(res.get("stories") or []))
                ns.append(len(res.get("peak_memories") or []))
                deg += int(bool(res.get("story_degraded")))
            sims = []
            for i in range(len(stories)):
                for j in range(i + 1, len(stories)):
                    sims.append(difflib.SequenceMatcher(None, stories[i], stories[j]).ratio())
            with lock:
                gen_res[arm][qid] = {"sims": sims, "chars": [len(s) for s in stories],
                                     "nodes": ns, "degraded": deg}
            print(f"[stab] gen {arm} {qid} chars={[len(s) for s in stories]} sim={sum(sims)/max(len(sims),1):.3f}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(ARMS)) as ex:
        list(ex.map(lambda ap: gen(*ap), ARMS))

    for arm, _ in ARMS:
        rows = list(gen_res[arm].values())
        all_sims = [x for r0 in rows for x in r0["sims"]]
        all_chars = [c for r0 in rows for c in r0["chars"]]
        node_ranges = [max(r0["nodes"]) - min(r0["nodes"]) for r0 in rows]
        out["generation"][arm] = {
            "n_queries": len(rows), "reps": args.reps,
            "char_similarity_mean": round(st.mean(all_sims), 4),
            "char_similarity_min": round(min(all_sims), 4),
            "chars_mean": round(st.mean(all_chars), 1),
            "chars_min": min(all_chars), "chars_max": max(all_chars),
            "node_count_range_mean": round(st.mean(node_ranges), 2),
            "degraded_total": sum(r0["degraded"] for r0 in rows),
        }
    p = ROOT / args.out
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stab] wrote {p} ({time.time()-t0:.0f}s)")
    for arm, _ in ARMS:
        print(arm, out["generation"][arm])


if __name__ == "__main__":
    main()
