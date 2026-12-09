# -*- coding: utf-8 -*-
"""δ × τ 四臂 judge 上下文：τ∈{0.30,0.45} × δ∈{0.05,0.10}，injected purposes。

δ=0.10 两臂复用 E16 的 `injected_0.30` / `injected_0.45` 故事块；
δ=0.05 两臂现场生成（StoryRank）。四臂逐题匿名打乱（seed 42）。

产出：eval/outputs/band_participation/context_tau_delta_judge.json
然后：
    python -m eval.judge_comprehensive --ctx <该文件> --out ... --relevance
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

E16_CTX = "eval/outputs/e16/context_e16_tau.json"
OUT = "eval/outputs/band_participation/context_tau_delta_judge.json"
SEED_K, MAX_HOPS = 5, 5
CONDS = [("tau0.30_d0.10", 0.30, 0.10), ("tau0.45_d0.10", 0.45, 0.10),
         ("tau0.30_d0.05", 0.30, 0.05), ("tau0.45_d0.05", 0.45, 0.05)]
LABELS = ["系统A", "系统B", "系统C", "系统D"]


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

    # 复用 E16 的 δ=0.10 两臂
    e16 = json.loads((ROOT / E16_CTX).read_text(encoding="utf-8"))
    reuse: Dict[str, Dict[str, Dict[str, str]]] = {}
    for row in e16["queries"]:
        lm = row.get("label_map") or {}
        reuse[row["query_id"]] = {
            "tau0.30_d0.10": {"story": row["systems"][lm["injected_0.30"]]["story"]},
            "tau0.45_d0.10": {"story": row["systems"][lm["injected_0.45"]]["story"]},
        }

    _, r = build_retriever(str(ROOT / "data/dba_eval/comprehensive_gold.yaml"),
                           vector_cache_key="comprehensive")

    out_queries = []
    for q in qs:
        qid = q["id"]
        blocks = dict(reuse.get(qid, {}))
        purposes = list(q.get("purposes") or []) or None
        for name, tau, delta in CONDS:
            if name in blocks:
                continue
            r.purpose_filter_threshold = tau
            r.peak_finder.peak_tolerance = delta
            r.peak_tolerance_ratio = 0.0
            res = r.retrieve_with_story(str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS,
                                        story=True, with_response=False, purpose=purposes)
            story = (res.get("stories") or [""])[0]
            blocks[name] = {"story": story, "n_nodes": len((res.get("path") or {}).get("nodes") or [])}
            print(f"[build] {qid} {name} nodes={blocks[name]['n_nodes']} "
                  f"story={len(story)} degraded={res.get('story_degraded')}", flush=True)
        # 逐题匿名打乱
        shuffled = list(CONDS)
        random.Random(f"42:{qid}").shuffle(shuffled)
        label_map = {name: LABELS[i] for i, (name, _, _) in enumerate(shuffled)}
        systems = {label_map[name]: blocks[name] for name, _, _ in CONDS}
        out_queries.append({"query_id": qid, "category": q.get("category", ""),
                            "query": q["text"], "systems": systems, "label_map": label_map})

    payload = {"meta": {"experiment": "tau_x_delta", "n": len(out_queries),
                        "conds": [c[0] for c in CONDS], "seed_k": SEED_K,
                        "max_hops": MAX_HOPS, "purposes": "injected from queries.yaml",
                        "reuse_d010": "E16 injected_0.30/injected_0.45",
                        "note": "四臂逐题匿名打乱（seed 42）；label_map 可还原"},
               "queries": out_queries}
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] 已写 {p}（{len(out_queries)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
