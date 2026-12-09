# -*- coding: utf-8 -*-
"""A′ 深度扫描 + B 污染注入（judge 上下文构建，v2）。

A′：固定 τ=0.30、δ=0.10（带全收）、patience=99（不早停），只改 max_hops=1/3/5。
    max_hops 是深度自变量。

B：固定 depth=5，三臂对比（**绕开 StoryRank**，避免注入被生成器忽略/合并）：
    clean        原深度 5 的 story
    +same_scene  clean story + 追加 K 个同场景节点正文（统一"补充记忆"格式）
    +off_scene   clean story + 追加 K 个离场节点正文（同格式）
    → +same vs +off 只差内容，隔离"离场污染"；clean vs +same 隔离"追加格式/篇幅"。

产出：
    eval/outputs/band_participation/context_depth_judge.json   (3 臂)
    eval/outputs/band_participation/context_contam_judge.json  (3 臂)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import yaml  # noqa: E402

from eval.run_p_baseline import _load_dotenv, build_retriever  # noqa: E402

OUTDIR = ROOT / "eval/outputs/band_participation"
TAU = 0.30
DELTA = 0.10
DEPTHS = [1, 3, 5]
K = 10
SEED_K = 5
LABELS = ["系统A", "系统B", "系统C"]


def _scene(nid: str) -> str:
    return nid[1] if len(nid) >= 2 else "?"


def _append(story: str, texts: List[str]) -> str:
    if not texts:
        return story
    body = "\n".join(f"- {t}" for t in texts)
    return f"{story}\n\n补充记忆：\n{body}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    with open(ROOT / "data/dba_eval/comprehensive_queries.yaml", encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]

    graph, r = build_retriever(str(ROOT / "data/dba_eval/comprehensive_gold.yaml"),
                               vector_cache_key="comprehensive")
    r.purpose_filter_threshold = TAU
    r.peak_finder.peak_tolerance = DELTA
    r.peak_tolerance_ratio = 0.0
    r.peak_finder.patience = 99  # 不早停

    nodes = dict(graph.graph.nodes(data=True))
    depth_rows, contam_rows = [], []

    for q in qs:
        qid = q["id"]
        purposes = list(q.get("purposes") or []) or None
        stories: Dict[int, str] = {}
        for k in DEPTHS:
            res = r.retrieve_with_story(str(q["text"]), seed_k=SEED_K, max_hops=k,
                                        story=True, with_response=False, purpose=purposes)
            stories[k] = (res.get("stories") or [""])[0]
            print(f"[depth] {qid} hop={k} story={len(stories[k])} "
                  f"deg={res.get('story_degraded')}", flush=True)

        conds = [(f"hop{k}", k) for k in DEPTHS]
        shuffled = list(conds)
        random.Random(f"depth:{qid}").shuffle(shuffled)
        lmap = {name: LABELS[i] for i, (name, _) in enumerate(shuffled)}
        depth_rows.append({"query_id": qid, "category": q.get("category", ""), "query": q["text"],
                           "systems": {lmap[name]: {"story": stories[k], "max_hops": k}
                                       for name, k in conds},
                           "label_map": lmap})

        # 污染：事后追加，保证 judge 可见
        gold = set(q.get("gold_expected") or [])
        gold_scenes = {_scene(g) for g in gold}
        same, off = [], []
        for nid, nd in nodes.items():
            if not nd.get("content"):
                continue
            (same if _scene(nid) in gold_scenes else off).append(nid)
        rnd = random.Random(f"contam:{qid}")
        rnd.shuffle(same)
        rnd.shuffle(off)
        same_txt = [nodes[n]["content"] for n in same[:K]]
        off_txt = [nodes[n]["content"] for n in off[:K]]
        clean = stories[5]
        arms = {"clean": clean,
                "+same_scene": _append(clean, same_txt),
                "+off_scene": _append(clean, off_txt)}
        conds2 = list(arms)
        shuf2 = list(conds2)
        random.Random(f"contam-anon:{qid}").shuffle(shuf2)
        lmap2 = {name: LABELS[i] for i, name in enumerate(shuf2)}
        contam_rows.append({"query_id": qid, "category": q.get("category", ""), "query": q["text"],
                            "systems": {lmap2[name]: {"story": arms[name], "arm": name}
                                        for name in conds2},
                            "label_map": lmap2})
        print(f"[contam] {qid} same_chars={len(arms['+same_scene'])-len(clean)} "
              f"off_chars={len(arms['+off_scene'])-len(clean)}", flush=True)

    for name, rows, extra in [
        ("context_depth_judge.json", depth_rows, {"depths": DEPTHS, "tau": TAU, "delta": DELTA}),
        ("context_contam_judge.json", contam_rows, {"depth": 5, "K": K, "tau": TAU, "delta": DELTA,
                                                    "format": "clean story + 追加'补充记忆'列表"}),
    ]:
        payload = {"meta": {"n": len(rows), "purposes": "injected from queries.yaml", **extra,
                            "note": "逐题匿名打乱"},
                   "queries": rows}
        p = OUTDIR / name
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[build] 已写 {p}（{len(rows)} 条）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
