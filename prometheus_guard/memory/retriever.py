"""
retriever.py - Prometheus-1 LogicGuard
ExperienceRetriever: 多路召回 + 加权融合检索器。
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from prometheus_guard.encoder import SemanticEncoder, get_global_encoder
from prometheus_guard.memory.indexer import ExperienceIndexer


class ExperienceRetriever:
    """经验检索器 - 多路召回（语义+实体+类型）+ 加权融合排序。"""

    def __init__(self, indexer: ExperienceIndexer):
        self.indexer = indexer
        self.encoder = get_global_encoder()

    def retrieve(self, statement: str, entities: list,
                 contradiction_type: Optional[str] = None,
                 top_k: int = 5) -> list:
        """多路召回 + 加权融合排序。
        返回: [{"id":..., "score":..., "sources":[...]}, ...]
        """
        semantic_hits = self._semantic_search(statement, top_k=20)
        entity_hits = self._entity_search(entities, top_k=20)
        type_hits = (self._type_search(contradiction_type, top_k=20)
                     if contradiction_type else [])

        fused = self._fuse_and_rank(semantic_hits, entity_hits, type_hits)
        return fused[:top_k]

    def _semantic_search(self, statement: str, top_k: int = 20) -> list:
        """语义向量检索 - 矩阵批量计算余弦相似度。"""
        idx = self.indexer.semantic_index
        if idx is None or idx.size == 0:
            return []

        query_vec = np.array(self.encoder.encode(statement))

        dot = np.dot(idx, query_vec)
        norm_idx = np.linalg.norm(idx, axis=1)
        norm_q = np.linalg.norm(query_vec)
        denom = norm_idx * norm_q + 1e-10
        similarities = dot / denom

        top_indices = np.argsort(similarities)[-top_k:][::-1]

        results = []
        for row_idx in top_indices:
            sim = float(similarities[row_idx])
            if sim > 0.3:
                exp_id = self.indexer.id_map.get(row_idx)
                if exp_id:
                    results.append({
                        "id": exp_id,
                        "similarity": sim,
                        "source": "semantic"
                    })
        return results

    def _entity_search(self, entities: list, top_k: int = 20) -> list:
        """实体倒排查找。"""
        candidate_ids: set = set()
        entities_idx = self.indexer.inverted_index.get("entities", {})
        for entity in entities:
            if entity in entities_idx:
                for eid in entities_idx[entity][:top_k]:
                    candidate_ids.add(eid)

        return [{"id": eid, "similarity": 1.0, "source": "entity"}
                for eid in list(candidate_ids)[:top_k]]

    def _type_search(self, contradiction_type: str, top_k: int = 20) -> list:
        """矛盾类型倒排查找。"""
        ctype_idx = self.indexer.inverted_index.get("contradiction_type", {})
        if contradiction_type in ctype_idx:
            ids = ctype_idx[contradiction_type][:top_k]
            return [{"id": eid, "similarity": 0.8, "source": "type"}
                    for eid in ids]
        return []

    def _fuse_and_rank(self, semantic: list, entity: list, type_: list) -> list:
        """加权融合排序: semantic=0.5, entity=0.3, type=0.2。"""
        scores: dict = {}
        sources: dict = {}

        for hit in semantic:
            eid = hit["id"]
            scores[eid] = scores.get(eid, 0) + hit["similarity"] * 0.5
            sources.setdefault(eid, []).append("semantic")

        for hit in entity:
            eid = hit["id"]
            scores[eid] = scores.get(eid, 0) + hit["similarity"] * 0.3
            sources.setdefault(eid, []).append("entity")

        for hit in type_:
            eid = hit["id"]
            scores[eid] = scores.get(eid, 0) + hit["similarity"] * 0.2
            sources.setdefault(eid, []).append("type")

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [{"id": eid, "score": score, "sources": sources.get(eid, [])}
                for eid, score in ranked]
