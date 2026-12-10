# -*- coding: utf-8 -*-
"""P0-2 多用户（群聊）gold + queries 构建。

做法：复用 comprehensive_gold 的目标用户叙事（163 节点），叠加：
- b 老马（技术主管，工作线）
- c 陈浩（老朋友，社交线）
- d 阿May（群友，数据线）
- 8 个目标用户桥接节点（共享事件/请教/团建）
- 3 个外部噪声节点（B 类，无连接）

ID 规则 `{subject}{scene}{index}`，subject ∈ {u,b,c,d,a,e}，scene ∈ {h,c,w,d,s,l,m}；
`nid[1]` 仍是场景，兼容现有分析脚本。

输出：
    data/dba_eval/multiuser_gold.yaml
    data/dba_eval/multiuser_queries.yaml
"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dba_pipeline.core.jump_axis import NodeType, RelationType  # noqa: E402

BASE_GOLD = "data/dba_eval/comprehensive_gold.yaml"
BASE_Q = "data/dba_eval/comprehensive_queries.yaml"
OUT_GOLD = "data/dba_eval/multiuser_gold.yaml"
OUT_Q = "data/dba_eval/multiuser_queries.yaml"

VALID_NODE_TYPE = {t.value for t in NodeType}
VALID_REL_TYPE = {r.value for r in RelationType}
VALID_SUBJECT = {"u", "b", "c", "d", "a", "e", "t"}
VALID_SCENE = {"h", "c", "w", "d", "s", "l", "m"}

NEW_NODES = [
    # ---- b 老马（技术主管） ----
    ("bw0", "老马是用户所在团队的技术主管", "person"),
    ("bw1", "老马负责后端代码评审，要求很严格", "status"),
    ("bw2", "老马在周会上提出先做A方案，B方案放二期", "action"),
    ("bw3", "老马订了周六团建的场地", "action"),
    ("bw4", "老马说年终奖大概年前发", "action"),
    ("bw5", "老马在项目上线当晚负责值班", "action"),
    ("bw6", "老马认为P0故障的根因是配置回滚", "reason"),
    ("bw7", "老马有一辆车，后座还能坐两个人", "status"),
    ("bw8", "老马劝用户先别急着跳槽，等年终奖定了再说", "action"),
    ("bs1", "老马在团建群里说他会带烧烤架", "action"),
    ("bs2", "老马和用户在公司楼下吃过牛肉面", "action"),
    # ---- c 陈浩（老朋友） ----
    ("cs0", "陈浩是用户的老朋友，性格开朗爱开玩笑", "person"),
    ("cs1", "陈浩这周六组织了聚餐", "action"),
    ("cs2", "陈浩在群里问大家想吃什么", "action"),
    ("cs3", "陈浩说散场后去吃烧烤", "action"),
    ("cs4", "陈浩说他们公司年终奖发得早", "action"),
    ("cs5", "陈浩最近在准备考研", "status"),
    ("cs6", "陈浩喜欢摄影，最近在研究光圈和快门", "action"),
    ("cs7", "陈浩约用户下周日一起逛街", "action"),
    ("cs8", "陈浩过生日时用户送了他一本书", "action"),
    ("cd1", "陈浩住在城东，离用户家很远", "status"),
    ("cd2", "陈浩养了一只柯基", "thing"),
    # ---- d 阿May（群友） ----
    ("dl0", "阿May做数据平台，已经换了新工作", "person"),
    ("dl1", "阿May推荐用Flyway做数据库迁移", "action"),
    ("dl2", "阿May提醒先在测试库试一遍再迁移", "action"),
    ("dl3", "阿May在学Spark", "action"),
    ("dl4", "阿May这周请假去参加培训", "action"),
    ("dl5", "阿May推荐了一本数据工程的书", "action"),
    ("ds1", "阿May在群里问有没有人玩狼人杀", "action"),
    ("ds2", "阿May说她们公司年终奖分两次发", "action"),
    ("ds3", "阿May周末常去图书馆", "action"),
    # ---- 目标用户桥接 ----
    ("us11", "用户在数据群里认识阿May", "action"),
    ("us12", "用户向阿May请教过数据库迁移", "action"),
    ("us13", "用户这周六参加团建，会晚到一小时", "action"),
    ("uw15", "用户觉得年终奖不到三个月就考虑跳槽", "status"),
    ("ud21", "用户中午常和老马在公司楼下吃牛肉面", "action"),
    ("us15", "用户参加过陈浩的生日会并送了一本书", "action"),
    ("ul22", "用户向阿May请教数据库迁移工具", "action"),
    ("ul23", "用户试用了阿May推荐的Flyway", "action"),
    # ---- 外部噪声（B 类，无连接） ----
    ("ew1", "外部群友说他所在公司年终奖分两次发", "action"),
    ("ew2", "外部群友说他在考注册会计师", "action"),
    ("ew3", "外部群友搬家到了城南", "action"),
]

NEW_EDGES = [
    # person -> 本人事实（social）
    ("bw0", "bw1", "social"), ("bw0", "bw2", "social"), ("bw0", "bw3", "social"),
    ("bw0", "bw4", "social"), ("bw0", "bw5", "social"), ("bw0", "bw6", "social"),
    ("bw0", "bw7", "social"), ("bw0", "bw8", "social"), ("bw0", "bs1", "social"),
    ("bw0", "bs2", "social"),
    ("cs0", "cs1", "social"), ("cs0", "cs2", "social"), ("cs0", "cs3", "social"),
    ("cs0", "cs4", "social"), ("cs0", "cs5", "social"), ("cs0", "cs6", "social"),
    ("cs0", "cs7", "social"), ("cs0", "cs8", "social"), ("cs0", "cd1", "social"),
    ("cs0", "cd2", "social"),
    ("dl0", "dl1", "social"), ("dl0", "dl2", "social"), ("dl0", "dl3", "social"),
    ("dl0", "dl4", "social"), ("dl0", "dl5", "social"), ("dl0", "ds1", "social"),
    ("dl0", "ds2", "social"), ("dl0", "ds3", "social"),
    # 跨用户人物对应
    ("bw0", "uw12", "social"), ("cs0", "us9", "social"), ("dl0", "us11", "social"),
    # 共享事件（scenario）
    ("bw3", "us13", "scenario"), ("bs1", "us13", "scenario"),
    ("bw4", "uw15", "scenario"), ("cs4", "uw15", "scenario"), ("ds2", "uw15", "scenario"),
    ("bw5", "uw4", "scenario"), ("bw5", "uw5", "scenario"),
    ("cs1", "us1", "scenario"), ("cs3", "us1", "scenario"),
    ("cs8", "us15", "scenario"),
    ("bs2", "ud21", "scenario"), ("ud21", "uw12", "scenario"),
    ("dl1", "ul22", "scenario"), ("dl2", "ul22", "scenario"), ("dl5", "ul22", "scenario"),
    ("ul23", "dl1", "scenario"),
    ("ds1", "us8", "scenario"),
    ("dl0", "us12", "scenario"),
]

NEW_QUERIES = [
    # 共享事件
    ("q101", "shared_event", "周六团建是谁订的场地？", ["了解团建安排"], ["bw3"]),
    ("q102", "shared_event", "团建老马会带什么？", ["了解团建安排"], ["bs1"]),
    ("q103", "shared_event", "年终奖是谁说年前发的？", ["了解年终奖"], ["bw4"]),
    ("q106", "shared_event", "项目上线那晚谁值班？", ["还原上线经过"], ["bw5"]),
    ("q117", "shared_event", "聚餐是谁组织的？", ["了解聚会安排"], ["cs1"]),
    ("q118", "shared_event", "聚餐散场后去哪？", ["了解聚会安排"], ["cs3"]),
    # 跨用户
    ("q104", "cross_user", "陈浩他们公司年终奖什么时候发？", ["了解他人情况"], ["cs4"]),
    ("q105", "cross_user", "阿May她们公司年终奖怎么发？", ["了解他人情况"], ["ds2"]),
    ("q107", "cross_user", "阿May推荐用什么做数据库迁移？", ["了解工具推荐"], ["dl1"]),
    ("q108", "cross_user", "陈浩最近在准备什么考试？", ["了解他人情况"], ["cs5"]),
    ("q109", "cross_user", "陈浩喜欢什么爱好？", ["了解他人情况"], ["cs6"]),
    ("q110", "cross_user", "老马觉得P0故障的根因是什么？", ["了解故障复盘"], ["bw6"]),
    ("q111", "cross_user", "老马的车能坐几个人？", ["了解出行安排"], ["bw7"]),
    ("q112", "cross_user", "陈浩住在哪？", ["了解他人情况"], ["cd1"]),
    ("q113", "cross_user", "陈浩养了什么宠物？", ["了解他人情况"], ["cd2"]),
    ("q119", "cross_user", "阿May在学什么技术？", ["了解他人情况"], ["dl3"]),
    ("q120", "cross_user", "阿May周末一般去哪？", ["了解他人情况"], ["ds3"]),
    ("q121", "cross_user", "老马劝用户跳槽了吗？", ["了解他人建议"], ["bw8"]),
    ("q122", "cross_user", "阿May推荐了什么书？", ["了解书单"], ["dl5"]),
]
# B 类：只属于外部噪声，与目标用户无连接
B_QUERIES = [
    ("q114", "b_class", "外部群友在考什么证？", ["ew2"]),
    ("q115", "b_class", "外部群友搬到哪了？", ["ew3"]),
    ("q116", "b_class", "外部群友公司的年终奖怎么发？", ["ew1"]),
]
# 跟随性意图：无单一 declared_user，锚点是话题参与者
FOLLOWUP_QUERIES = [
    ("q201", "follow_up", "那年终奖到底年前能不能发？", ["延续年终奖话题"],
     ["bw4", "cs4", "ds2"], "topic_bonus", ["u", "b", "c", "d"]),
    ("q202", "follow_up", "团建那天几点集合？", ["延续团建话题"],
     ["bw3", "us13"], "topic_teambuilding", ["u", "b"]),
]


def _subject_scene(nid: str):
    return nid[0], (nid[1] if len(nid) > 1 else "")


def main() -> None:
    base = yaml.safe_load(open(ROOT / BASE_GOLD, encoding="utf-8"))
    nodes = list(base["nodes"])
    edges = list(base["edges"])
    have = {n["id"] for n in nodes}
    for nid, content, typ in NEW_NODES:
        if nid in have:
            raise SystemExit(f"重复 id: {nid}")
        nodes.append({"id": nid, "content": content, "type": typ,
                      "deprecated": False, "forgotten": False})
        have.add(nid)

    edge_keys = {(e["from"], e["to"], e["type"]) for e in edges}
    added = 0
    for frm, to, typ in NEW_EDGES:
        for a, b in ((frm, to), (to, frm)) if typ in ("social", "scenario", "attribute") else ((frm, to),):
            if (a, b, typ) not in edge_keys:
                edges.append({"from": a, "to": b, "type": typ})
                edge_keys.add((a, b, typ))
                added += 1

    # 校验
    ids = {n["id"] for n in nodes}
    for n in nodes:
        subj, sc = _subject_scene(n["id"])
        if subj not in VALID_SUBJECT or sc not in VALID_SCENE:
            raise SystemExit(f"非法 id: {n['id']}")
        if n["type"] not in VALID_NODE_TYPE:
            raise SystemExit(f"非法 node_type: {n['id']} {n['type']}")
    for e in edges:
        if e["from"] not in ids or e["to"] not in ids:
            raise SystemExit(f"边端点不存在: {e}")
        if e["type"] not in VALID_REL_TYPE:
            raise SystemExit(f"非法 rel_type: {e['type']}")

    out = {"nodes": nodes, "edges": edges}
    (ROOT / OUT_GOLD).write_text(
        yaml.safe_dump(out, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # queries：复用 base，追加新查询
    bq = yaml.safe_load(open(ROOT / BASE_Q, encoding="utf-8"))["queries"]
    qs = list(bq)
    existing = {q["id"] for q in qs}
    for qid, cat, text, purposes, gold in NEW_QUERIES:
        if qid in existing:
            continue
        qs.append({"id": qid, "category": cat, "text": text,
                   "purposes": purposes, "gold_expected": gold})
    for qid, cat, text, off in B_QUERIES:
        qs.append({"id": qid, "category": cat, "text": text,
                   "purposes": ["了解外部信息"], "gold_expected": [],
                   "off_user_expected": off, "b_class": True})
    for qid, cat, text, purposes, gold, topic, parts in FOLLOWUP_QUERIES:
        qs.append({"id": qid, "category": cat, "text": text, "purposes": purposes,
                   "gold_expected": gold, "intent_mode": "follow_up",
                   "declared_user": None, "topic_id": topic,
                   "topic_participants": parts})
    (ROOT / OUT_Q).write_text(
        yaml.safe_dump({"queries": qs}, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # 统计
    import collections
    print(f"nodes={len(nodes)} edges={len(edges)} (+{added}) queries={len(qs)}")
    print("subject:", dict(collections.Counter(n["id"][0] for n in nodes)))
    print("scene:", dict(collections.Counter(n["id"][1] for n in nodes)))
    print("type:", dict(collections.Counter(n["type"] for n in nodes)))
    print(f"written {OUT_GOLD}, {OUT_Q}")


if __name__ == "__main__":
    main()
