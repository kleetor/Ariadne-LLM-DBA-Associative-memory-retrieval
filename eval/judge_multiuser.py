# -*- coding: utf-8 -*-
"""多用户（群聊）6 维 judge：归属正确性/覆盖度/群体建模度/范围控制/相关性/易理解性。

与 judge_comprehensive 的区别：
- 评测对象是“当前话题相关的用户群体”，不是单用户；
- 每条 query 带 declared_user / intent_mode / allowed_subjects；
- allowed_subjects 内的其他参与者不算污染，只有范围外内容扣“范围控制”。

用法：
    python -m eval.judge_multiuser --ctx eval/outputs/band_participation/context_multiuser_smoke.json \
        --out eval/outputs/band_participation/judge_multiuser_smoke_qwen.json --limit 6
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate

from eval.judge_comprehensive import _align_keys, _extract_json, _load_dotenv, build_judge_llm

ROOT = Path(__file__).resolve().parent.parent
DIMS = ["覆盖度", "群体建模度", "话题延续性", "相关性", "易理解性"]

SYSTEM = """你是群聊记忆上下文的评测员。给定一条群聊消息和两个系统提供的记忆上下文块，按 5 维各打 1-5 分：
1) 覆盖度：与 query 相关的目标参与者及其互动/共同事件是否齐全。
2) 群体建模度：是否把相关参与者之间的关系、共同事件、彼此态度建起来。
3) 话题延续性：intent_mode=follow_up 时，是否延续了当前话题（参与者/事件/态度）；explicit 时按与 query 意图的衔接打分。
4) 相关性：是否贴着 query 的意图/话题。
5) 易理解性：叙事是否清楚、不混乱。
注意：allowed_subjects 内的其他参与者（如共享事件里的同事/朋友）不算问题；范围越界由程序化指标单独统计，不在本评分内。
只输出 JSON 对象，不要解释：最外层的键必须与上下文块的标题（## 后的名字）完全一致，每个值是五个维度名到 1-5 分的映射。"""

HUMAN = """{query}

{blocks}"""


def main() -> int:
    ap = argparse.ArgumentParser(description="多用户 6 维 judge")
    ap.add_argument("--ctx", default="eval/outputs/band_participation/context_multiuser_smoke.json")
    ap.add_argument("--out", default="eval/outputs/band_participation/judge_multiuser_smoke_qwen.json")
    ap.add_argument("--model", default="qwen3.8-flash")
    ap.add_argument("--reasoning-effort", default=None,
                    help="透传 reasoning_effort（如 low）：gpt 系模型不支持 thinking 开关，靠它压延迟")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--attempts", type=int, default=5)
    args = ap.parse_args()

    _load_dotenv(ROOT / ".env")
    llm = build_judge_llm(args.model, reasoning_effort=args.reasoning_effort)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", HUMAN)])
    chain = prompt | llm
    ctx = json.loads((ROOT / args.ctx).read_text(encoding="utf-8"))
    rows = ctx["queries"][:args.limit] if args.limit else ctx["queries"]

    results = []
    for r in rows:
        meta = (f"query: {r['query']}\ncategory: {r.get('category','')}\n"
                f"declared_user: {r['declared_user']}\nintent_mode: {r['intent_mode']}\n"
                f"allowed_subjects: {r['allowed_subjects']}")
        blocks = r["systems"]
        rendered = "\n\n".join(f"## {name}\n{json.dumps(blk, ensure_ascii=False)}"
                               for name, blk in blocks.items())
        data = {}
        for att in range(args.attempts):
            try:
                resp = chain.invoke({"query": meta, "blocks": rendered})
                data = _extract_json(resp.content) if getattr(resp, "content", None) else {}
                if isinstance(data, dict) and any(
                        isinstance(data.get(n), dict) and any(float(v) > 0 for v in data[n].values())
                        for n in blocks):
                    break
            except Exception:
                data = {}
            time.sleep(2 * (att + 1))
        aligned = _align_keys(data, list(blocks)) if isinstance(data, dict) else {}
        scores = {n: {d: float((aligned.get(n) or {}).get(d, 0)) for d in DIMS} for n in blocks}
        results.append({"query_id": r["query_id"], "category": r.get("category", ""),
                        "query": r["query"], "label_map": r.get("label_map"),
                        "meta": {"declared_user": r["declared_user"],
                                 "intent_mode": r["intent_mode"],
                                 "allowed_subjects": r["allowed_subjects"]},
                        "scores": scores})
        line = "  ".join(f"{n}:" + "/".join(f"{scores[n][d]:.0f}" for d in DIMS) for n in blocks)
        print(f"[judge] {r['query_id']} ({r.get('category','')}) {line}", flush=True)

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"meta": {"judge_model": llm.model_name, "ctx": args.ctx,
                                        "rubric": DIMS, "n": len(results)},
                               "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[judge] 已写 {out}（{len(results)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
