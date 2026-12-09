# -*- coding: utf-8 -*-
"""补齐 τ×δ 4×4 judge 网格。

已有（复用）：
- τ=0.30 行：context_delta_curve_judge.json（δ=0/0.02/0.05/0.10）
- τ=0.45 的 δ=0.05/0.10：context_tau_delta_judge.json
- τ=0.00 / 0.55 的 δ=0.10：E16 context_e16_tau.json（injected_0.00 / injected_0.55）

需生成：8 个缺失格
- τ=0.00：δ=0/0.02/0.05
- τ=0.45：δ=0/0.02
- τ=0.55：δ=0/0.02/0.05

每行输出一个 4 臂上下文（δ 四档，逐题匿名），交给 judge_comprehensive。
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

D30 = "eval/outputs/band_participation/context_delta_curve_judge.json"
TD = "eval/outputs/band_participation/context_tau_delta_judge.json"
E16 = "eval/outputs/e16/context_e16_tau.json"
OUTDIR = "eval/outputs/band_participation"
DELTAS = [0.0, 0.02, 0.05, 0.10]
LABELS = ["系统A", "系统B", "系统C", "系统D"]
TAUS = [0.0, 0.45, 0.55]   # τ=0.30 行已有
SEED_K, MAX_HOPS = 5, 5


def _qid_delta(cond: str):
    if cond.startswith("delta"):
        return float(cond.replace("delta", ""))
    if "_d" in cond:
        return float(cond.split("_d")[1])
    return None


def _stories(path: str, only_tau=None) -> Dict[str, Dict[float, str]]:
    """从已有上下文抽 {qid: {delta: story}}；only_tau 用于只取某一 τ 臂。"""
    p = ROOT / path
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    out: Dict[str, Dict[float, str]] = {}
    for row in data["queries"]:
        lm = row.get("label_map") or {}
        for cond, label in lm.items():
            if only_tau is not None:
                if not cond.startswith(f"tau{only_tau:.2f}_"):
                    continue
            d = _qid_delta(cond)
            blk = row["systems"].get(label) or {}
            if d is not None and blk.get("story"):
                out.setdefault(row["query_id"], {})[d] = blk["story"]
    return out


def _stories_e16() -> Dict[str, Dict[float, str]]:
    """E16 的 injected_0.00 / 0.55 是 τ 臂、δ=0.10。"""
    data = json.loads((ROOT / E16).read_text(encoding="utf-8"))
    out: Dict[str, Dict[float, str]] = {}
    for row in data["queries"]:
        lm = row.get("label_map") or {}
        for arm, tau in (("injected_0.00", 0.0), ("injected_0.55", 0.55)):
            label = lm.get(arm)
            if label and (row["systems"].get(label) or {}).get("story"):
                out.setdefault(row["query_id"], {})[tau] = row["systems"][label]["story"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    with open(ROOT / "data/dba_eval/comprehensive_queries.yaml", encoding="utf-8") as f:
        qs = [q for q in yaml.safe_load(f)["queries"] if q.get("category") != "abstention"]
    if args.limit:
        qs = qs[:args.limit]

    s30 = _stories(D30)
    s45 = _stories(TD, only_tau=0.45)
    se16 = _stories_e16()

    _, r = build_retriever(str(ROOT / "data/dba_eval/comprehensive_gold.yaml"),
                           vector_cache_key="comprehensive")

    for tau in TAUS:
        out_queries = []
        for q in qs:
            qid = q["id"]
            blocks: Dict[float, str] = {}
            # 复用
            if tau == 0.30:
                blocks.update(s30.get(qid, {}))
            elif tau == 0.45:
                for d, s in s45.get(qid, {}).items():
                    if d in (0.05, 0.10):
                        blocks[d] = s
            for d, s in se16.get(qid, {}).items():
                if abs(d - tau) < 1e-9:
                    blocks[0.10] = s
            # 生成缺失
            r.purpose_filter_threshold = tau
            for d in DELTAS:
                if d in blocks:
                    continue
                r.peak_finder.peak_tolerance = d
                r.peak_tolerance_ratio = 0.0
                res = r.retrieve_with_story(
                    str(q["text"]), seed_k=SEED_K, max_hops=MAX_HOPS, story=True,
                    with_response=False, purpose=list(q.get("purposes") or []) or None)
                blocks[d] = (res.get("stories") or [""])[0]
                print(f"[build] τ={tau:.2f} δ={d:.2f} {qid} "
                      f"nodes={len((res.get('path') or {}).get('nodes') or [])} "
                      f"degraded={res.get('story_degraded')}", flush=True)
            # 组装 + 匿名
            conds = [(f"delta{d:.2f}", d) for d in DELTAS]
            shuffled = list(conds)
            random.Random(f"full:{tau:.2f}:{qid}").shuffle(shuffled)
            label_map = {name: LABELS[i] for i, (name, _) in enumerate(shuffled)}
            systems = {}
            for name, d in conds:
                systems[label_map[name]] = {"story": blocks[d], "delta": d}
            out_queries.append({"query_id": qid, "category": q.get("category", ""),
                                "query": q["text"], "systems": systems, "label_map": label_map})
        payload = {"meta": {"experiment": "fullgrid_row", "tau": tau, "n": len(out_queries),
                            "deltas": DELTAS, "purposes": "injected from queries.yaml",
                            "note": "每行 4 臂（δ 四档）逐题匿名（seed=full:tau:qid）"},
                   "queries": out_queries}
        p = ROOT / OUTDIR / f"context_fullgrid_tau{tau:.2f}.json"
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[build] 已写 {p}（{len(out_queries)} 条）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
