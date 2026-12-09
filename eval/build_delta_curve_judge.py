# -*- coding: utf-8 -*-
"""补齐 τ=0.30 下的 δ 四点 judge 曲线：δ ∈ {0, 0.02, 0.05, 0.10}。

δ=0.05 / 0.10 两臂复用 `context_tau_delta_judge.json` 的 tau0.30 故事块；
δ=0 / 0.02 两臂现场生成（StoryRank）。injected purposes，四臂逐题匿名打乱（seed 7）。

产出：eval/outputs/band_participation/context_delta_curve_judge.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

PREV = "eval/outputs/band_participation/context_tau_delta_judge.json"
OUT = "eval/outputs/band_participation/context_delta_curve_judge.json"
TAU = 0.30
CONDS = [("delta0.00", 0.0), ("delta0.02", 0.02), ("delta0.05", 0.05), ("delta0.10", 0.10)]
LABELS = ["系统A", "系统B", "系统C", "系统D"]
SEED_K, MAX_HOPS = 5, 5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    with open(ROOT / "data/dba_eval/comprehensive_queries.yaml", encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]

    prev = json.loads((ROOT / PREV).read_text(encoding="utf-8"))
    reuse: Dict[str, Dict[str, str]] = {}
    for row in prev["queries"]:
        lm = row.get("label_map") or {}
        reuse[row["query_id"]] = {
            "delta0.05": row["systems"][lm["tau0.30_d0.05"]]["story"],
            "delta0.10": row["systems"][lm["tau0.30_d0.10"]]["story"],
        }

    _, r = build_retriever(str(ROOT / "data/dba_eval/comprehensive_gold.yaml"),
                           vector_cache_key="comprehensive")
    r.purpose_filter_threshold = TAU

    out_queries = []
    for q in qs:
        qid = q["id"]
        blocks = {k: {"story": v} for k, v in reuse.get(qid, {}).items()}
        purposes = list(q.get("purposes") or []) or None
        for name, delta in CONDS:
            if name in blocks:
                continue
            r.peak_finder.peak_tolerance = delta
            r.peak_tolerance_ratio = 0.0
            res = r.retrieve_with_story(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                        story=True, with_response=False, purpose=purposes)
            story = (res.get("stories") or [""])[0]
            blocks[name] = {"story": story,
                            "n_nodes": len((res.get("path") or {}).get("nodes") or [])}
            print(f"[build] {qid} {name} nodes={blocks[name]['n_nodes']} "
                  f"story={len(story)} degraded={res.get('story_degraded')}", flush=True)
        shuffled = list(CONDS)
        random.Random(f"7:{qid}").shuffle(shuffled)
        label_map = {name: LABELS[i] for i, (name, _) in enumerate(shuffled)}
        out_queries.append({"query_id": qid, "category": q.get("category", ""),
                            "query": q["text"],
                            "systems": {label_map[name]: blocks[name] for name, _ in CONDS},
                            "label_map": label_map})

    payload = {"meta": {"experiment": "delta_curve_at_tau0.30", "n": len(out_queries),
                        "tau": TAU, "deltas": [d for _, d in CONDS], "seed_k": SEED_K,
                        "max_hops": MAX_HOPS, "purposes": "injected from queries.yaml",
                        "reuse": "delta0.05/0.10 from context_tau_delta_judge.json",
                        "note": "四臂逐题匿名打乱（seed 7）"},
               "queries": out_queries}
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] 已写 {p}（{len(out_queries)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
