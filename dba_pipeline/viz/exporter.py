# SPDX-License-Identifier: AGPL-3.0-only

"""
DBA 3D 可视化 — 图谱导出器

将 MemoryGraph 转换为 3d-force-graph 可消费的 JSON 格式。
"""

import json
from dba_pipeline.graph.memory_graph import MemoryGraph

# 节点类型 → 半径映射
_RADIUS_MAP = {
    "STATUS": 5.5,
    "REASON": 5.5,
    "ACTION": 5.5,
    "THING": 4.5,
    "PERSON": 4.5,
    "EMOTION": 4.5,
}


def to_3dforcegraph(graph: MemoryGraph) -> dict:
    """将 MemoryGraph 导出为 3d-force-graph JSON

    节点格式:
        {id, label, node_type, content,
         deprecated, forgotten, in_degree, out_degree, radius}

    边格式:
        {source, target, rel_type, bidirectional,
         deprecated_src, deprecated_dst}

    Returns:
        {"nodes": [...], "links": [...], "stats": {...}}
    """
    degrees = precompute_degrees(graph)
    nodes = _export_nodes(graph, degrees)
    links = _export_links(graph)
    stats = _export_stats(graph, degrees)

    return {"nodes": nodes, "links": links, "stats": stats}


def to_3dforcegraph_json(graph: MemoryGraph, indent: int = 2) -> str:
    """导出为 JSON 字符串"""
    return json.dumps(to_3dforcegraph(graph), indent=indent, ensure_ascii=False)


# ---- 内部 ----

def precompute_degrees(graph: MemoryGraph) -> dict:
    """计算每个节点的入/出度并**返回**，不修改图本身。

    早期实现把这些度写进 `node["metadata"]`，等于在"只读导出"里改动了共享的
    权威图对象，与并发读写存在竞态；改为返回值传递。
    """
    return {
        nid: (graph.graph.in_degree(nid), graph.graph.out_degree(nid))
        for nid in graph.graph.nodes()
    }


# 需要从 graph 节点 metadata 里透传到前端的字段
_METADATA_KEYS = ("channel", "title", "tags", "observed_at", "created_at",
                  "fidelity", "source_hint", "time_inferred")


def _export_nodes(graph: MemoryGraph, degrees: dict = None) -> list:
    if degrees is None:
        degrees = precompute_degrees(graph)
    nodes = []
    for nid, data in graph.graph.nodes(data=True):
        raw_type = data["node_type"].value if hasattr(data["node_type"], "value") else str(data["node_type"])
        in_deg, out_deg = degrees.get(nid, (0, 0))

        # 只挑约定字段透传，避免前端拿到内部 dump 的杂项 key
        raw_meta = data.get("metadata") or {}
        meta = {k: raw_meta[k] for k in _METADATA_KEYS if k in raw_meta}

        # 内容必须是字符串：手工/异常写入的非字符串内容不能让整张图谱导出 500
        content = data.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)

        nodes.append({
            "id": nid,
            "label": content[:50],
            "node_type": raw_type.upper(),
            "content": content,
            "deprecated": data.get("deprecated", False),
            "forgotten": data.get("forgotten", False),
            "in_degree": in_deg,
            "out_degree": out_deg,
            "radius": _RADIUS_MAP.get(raw_type.upper(), 2.5),
            "metadata": meta,
        })
    return nodes


# 双向关系类型（RelationType 枚举值为小写；此前误写成大写导致去重/标记恒失效）
_BIDIRECTIONAL_TYPES = frozenset({"scenario", "social", "attribute"})


def _rel_type_of(data: dict) -> str:
    rel = data.get("rel_type")
    rel_type = rel.value if hasattr(rel, "value") else str(rel)
    return rel_type.lower()


def _iter_export_links(graph: MemoryGraph):
    """按导出规则遍历边：双向类型的反向边只保留第一条（前端自己画双向箭头）。"""
    seen = set()
    for u, v, data in graph.graph.edges(data=True):
        rel_type = _rel_type_of(data)
        if rel_type in _BIDIRECTIONAL_TYPES:
            # key 必须含 rel_type：不同类型反向边（如 A-social-B 与 B-scenario-A）
            # 是合法共存的独立关系，不能按节点对误去重
            key = (tuple(sorted((u, v))), rel_type)
            if key in seen:
                continue
            seen.add(key)
        yield u, v, rel_type, data


def exported_link_count(graph: MemoryGraph) -> int:
    """导出后的 links 条数（供前端轮询与 stats 对齐：原始边数含被去重的反向边）。"""
    return sum(1 for _ in _iter_export_links(graph))


def _export_links(graph: MemoryGraph) -> list:
    links = []
    for u, v, rel_type, data in _iter_export_links(graph):
        src_dep = graph.graph.nodes[u].get("deprecated", False)
        dst_dep = graph.graph.nodes[v].get("deprecated", False)

        links.append({
            "source": u,
            "target": v,
            "rel_type": rel_type,
            "bidirectional": rel_type in _BIDIRECTIONAL_TYPES,
            "deprecated_src": src_dep,
            "deprecated_dst": dst_dep,
        })

    return links


def _export_stats(graph: MemoryGraph, degrees: dict) -> dict:
    deprecated = 0
    forgotten = 0
    orphaned = 0
    for nid, d in graph.graph.nodes(data=True):
        if d.get("deprecated"):
            deprecated += 1
        if d.get("forgotten"):
            forgotten += 1
        if not d.get("deprecated") and not d.get("forgotten"):
            in_deg, out_deg = degrees.get(nid, (0, 0))
            if in_deg == 0 and out_deg == 0:
                orphaned += 1
    return {
        "total_nodes": graph.node_count,
        "total_edges": graph.edge_count,
        "deprecated": deprecated,
        "forgotten": forgotten,
        "orphans": orphaned,
    }
