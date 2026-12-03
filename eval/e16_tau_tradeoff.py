# -*- coding: utf-8 -*-
"""E16：目的过滤阈值 τ 的取舍曲线（无帧）。

设计
----
固定目的表示（数据集 purposes 注入）、关闭帧，只改变 `purpose_filter_threshold`。
基线臂复用 E4 purpose 批次（同一代码、同一 τ=0.30、同一 70 条 query）的 full / no_purpose，
避免重复生成；本脚本只补 τ=0 / 0.45 / 0.55 以及 inferred 目的臂。

输出
----
`eval/outputs/e16/context_e16_tau.json`，可直接交给 `judge_comprehensive`。
每行含匿名后的 systems（系统A..G）、label_map、逐臂统计。

用法
----
    python -m eval.e16_tau_tradeoff
    python -m eval.e16_tau_tradeoff --taus 0 0.45 0.55 --inferred-taus 0.30 0.45
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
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
BASE_CTX = "eval/outputs/e4/context_e4_purpose_current.json"
OUT = "eval/outputs/e16/context_e16_tau.json"


def _commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                              capture_output=True, text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _load_queries(path: str, limit: int = 0) -> Dict[str, Dict[str, Any]]:
    with open(ROOT / path, encoding="utf-8") as f:
        qs = yaml.safe_load(f)["queries"]
    if limit:
        qs = qs[:limit]
    return {str(q["id"]): q for q in qs}


def _load_base() -> Dict[str, Dict[str, Any]]:
    """把 E4 的匿名块还原成 full / no_purpose，返回 {qid: {arm: block}}。"""
    path = ROOT / BASE_CTX
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = {}
    for row in data.get("queries", []):
        inv = {lab: arm for arm, lab in (row.get("label_map") or {}).items()}
        blocks = {}
        for label, block in (row.get("systems") or {}).items():
            arm = inv.get(label, label)
            if arm == "full":
                blocks["injected_0.30"] = block
            elif arm == "no_purpose":
                blocks["no_purpose"] = block
        out[str(row["query_id"])] = blocks
    return out


def _arm_key(kind: str, tau: float) -> str:
    return f"{kind}_{tau:.2f}"


def _run_one(retriever, q: Dict[str, Any], *, tau: float, kind: str) -> Dict[str, Any]:
    retriever.purpose_filter_threshold = float(tau)
    kw: Dict[str, Any] = {"with_response": False}
    if kind == "injected":
        kw["purpose"] = list(q["purposes"])
    elif kind == "inferred":
        pass  # 不传 purpose，走内部推断
    elif kind == "no_purpose":
        kw["purpose_blind"] = True
    else:
        raise ValueError(kind)

    res = retriever.retrieve_with_story(str(q["text"]), **kw)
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
    ap = argparse.ArgumentParser(description="E16 τ 取舍曲线")
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--yaml", default=GOLD)
    ap.add_argument("--base-ctx", default=BASE_CTX,
                    help="复用 E4 full/no_purpose 的上下文（不存在则现场跑 τ=0.30 与 no_purpose）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--taus", nargs="*", type=float, default=[0.0, 0.45, 0.55],
                    help="新增的注入目的 τ 臂（0.30 默认从 base 复用）")
    ap.add_argument("--inferred-taus", nargs="*", type=float, default=[0.30, 0.45],
                    help="推断目的臂的 τ")
    ap.add_argument("--seed-k", type=int, default=5)
    ap.add_argument("--include-abstention", action="store_true",
                    help="默认排除 abstention，与 E4/E3 judge 口径一致")
    ap.add_argument("--vector-cache-key", default="comprehensive")
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    qmap = _load_queries(args.queries, args.limit)
    if not args.include_abstention:
        qmap = {k: v for k, v in qmap.items() if v.get("category") != "abstention"}
    base = _load_base() if args.base_ctx else {}
    base_path = ROOT / args.base_ctx
    if not base and base_path.exists():
        print(f"[E16] 警告：{base_path} 为空，改为现场生成 0.30/no_purpose", flush=True)

    _, retriever = build_retriever(str(ROOT / args.yaml), vector_cache_key=args.vector_cache_key)

    arms: List[str] = []
    for tau in args.taus:
        arms.append(_arm_key("injected", tau))
    for tau in args.inferred_taus:
        arms.append(_arm_key("inferred", tau))
    if base:
        arms += ["injected_0.30", "no_purpose"]
    else:
        arms += ["injected_0.30", "no_purpose"]
    # 去重并保持顺序
    seen = set()
    arms = [a for a in arms if not (a in seen or seen.add(a))]

    print(f"[E16] queries={len(qmap)} base={'reuse' if base else 'none'} "
          f"arms={arms} commit={_commit()} emb={os.environ.get('EMBEDDING_MODEL')}", flush=True)

    rows = []
    for qid, q in qmap.items():
        blocks: Dict[str, Dict[str, Any]] = dict(base.get(qid, {}))

        # base 缺失时补 0.30 / no_purpose
        if "injected_0.30" not in blocks:
            blocks["injected_0.30"] = _run_one(retriever, q, tau=0.30, kind="injected")
        if "no_purpose" not in blocks:
            blocks["no_purpose"] = _run_one(retriever, q, tau=0.30, kind="no_purpose")

        for tau in args.taus:
            if abs(tau - 0.30) < 1e-9:
                continue
            key = _arm_key("injected", tau)
            blocks[key] = _run_one(retriever, q, tau=tau, kind="injected")
        for tau in args.inferred_taus:
            key = _arm_key("inferred", tau)
            blocks[key] = _run_one(retriever, q, tau=tau, kind="inferred")

        # 逐题匿名打乱，避免位置/名称偏好
        ordered = list(arm for arm in arms if arm in blocks)
        random.Random(f"e16:{qid}:42").shuffle(ordered)
        labels = [f"系统{chr(ord('A') + i)}" for i in range(len(ordered))]
        label_map = dict(zip(ordered, labels))
        systems = {label_map[arm]: blocks[arm] for arm in ordered}

        rows.append({
            "query_id": qid,
            "category": q.get("category", ""),
            "query": q["text"],
            "systems": systems,
            "label_map": label_map,
        })
        n = len(blocks)
        print(f"  {qid} [{q.get('category','')}] arms={n} "
              f"tau0={len(blocks.get('injected_0.00',{}).get('story',''))}字 "
              f"tau45={len(blocks.get('injected_0.45',{}).get('story',''))}字 "
              f"tau55={len(blocks.get('injected_0.55',{}).get('story',''))}字", flush=True)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "meta": {
            "experiment": "E16",
            "design": "fixed injected purposes, no frame; sweep purpose_filter_threshold",
            "code": _commit(),
            "embedding": os.environ.get("EMBEDDING_MODEL"),
            "query_set": args.queries,
            "base_ctx": args.base_ctx if base else None,
            "taus": args.taus,
            "inferred_taus": args.inferred_taus,
            "arms": arms,
            "no_purpose_note": "purpose_blind=True; threshold irrelevant",
        },
        "queries": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[E16] wrote {out_path}（{len(rows)} 条）")


if __name__ == "__main__":
    main()
