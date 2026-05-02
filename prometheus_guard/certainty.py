"""
certainty.py - Prometheus-1 LogicGuard
CertaintyGrader: two-phase epistemic boundary marker.
"""
from typing import Dict, List, Optional

import re

from prometheus_guard.signals import CertaintyLevel
from prometheus_guard.encoder import SemanticEncoder
from prometheus_guard.commonsense import CommonsenseKB


class ContextExtractor:
    """Extracts temporary context constraints from the input text."""

    def __init__(self):
        self._constraint_patterns = [
            (re.compile(r'([^，。！？；\n]+(?:温度|速度|距离|时间|数量|重量|高度|深度|频率|幅度|周期|气温|降雨|排放|浓度|压力|湿度|密度|面积|体积|比例|比率|程度|水平|标准|范围)[^，。！？；\n]*'
                        r'(?:[为是达到有在约][^\d]*|(?:\d+(?:\.\d+)?)\s*(?:度|米|公里|小时|分钟|秒|千克|克|吨|个百分点|倍|年|亿)?))'),
             'measurement'),
            (re.compile(r'([^，。！？；\n]+(?:定义|设定|假设|已知|根据|规定|前提|前提条件|约束|假如|如果|在.*情况下|当.*时)[^，。！？；\n]+)'), 'definition'),
            (re.compile(r'([^，。！？；\n]+(?:位于|处于|在|从|于|到达|出发|前往)[^，。！？；\n]+(?:城市|国家|地点|位置|地区|区域|地带))'), 'location'),
            (re.compile(r'([^，。！？；\n]+(?:属于|是一种|类别|归为|分类为|划分|具有.*属性)[^，。！？；\n]+)'), 'classification'),
            (re.compile(r'([^，。！？；\n]+(?:通常|一般|往往|总是|从不|永远|一直|总是|普遍|常见)[^，。！？；\n]+)'), 'generality'),
        ]

    def extract(self, text: str) -> Dict[str, List[str]]:
        constraints = {}
        for pattern, constraint_type in self._constraint_patterns:
            matches = pattern.findall(text)
            if matches:
                for m in matches:
                    clean = m.strip() if isinstance(m, str) else str(m[0]).strip()
                    if clean and len(clean) >= 3:
                        constraints.setdefault(constraint_type, []).append(clean)
        return constraints


class CertaintyGrader:
    """Two-phase epistemic boundary marker for factual statements.

    Phase 1: hard rule matching via CommonsenseKB cache + context constraints
    Phase 2: soft judgment via semantic similarity + adversarial discriminator
    """

    SIMILARITY_THRESHOLD = 0.6
    SPECULATIVE_SCORE_THRESHOLD = 0.6
    HARD_MATCH_FULL_THRESHOLD = 0.7
    HARD_MATCH_NONE_THRESHOLD = 0.2

    SPECULATIVE_MARKERS = [
        '如果', '假如', '假设', '可能', '也许', '大概', '或许',
        '预计', '推测', '估计', '预期', '有望', '或将',
        '未必', '说不定', '或',
    ]

    def __init__(self, commonsense_kb: CommonsenseKB,
                 context_extractor: ContextExtractor,
                 encoder: SemanticEncoder,
                 discriminator=None,
                 reflection_loop=None):
        self.commonsense = commonsense_kb
        self.context = context_extractor
        self.encoder = encoder
        self.discriminator = discriminator
        self.reflection_loop = reflection_loop

    def grade(self, statement: str, entities: list = None,
              relations: list = None) -> dict:
        entities = entities or []
        relations = relations or []

        constraints = self.context.extract(statement)

        match_result = self._hard_match(statement, entities, relations, constraints)

        has_speculative_language = self._has_speculative_markers(statement)

        if match_result == "full" and not has_speculative_language:
            return {
                "level": CertaintyLevel.VERIFIED,
                "score": 1.0,
                "evidence": self._collect_evidence(statement, entities, constraints),
                "missing_evidence": "",
                "recommendation": ""
            }
        elif match_result == "none":
            return {
                "level": CertaintyLevel.UNKNOWN,
                "score": 0.0,
                "evidence": [],
                "missing_evidence": f"陈述核心前提'{statement[:50]}'无任何约束集支撑",
                "recommendation": ""
            }

        return self._soft_judge(statement, entities, relations, constraints)

    def _hard_match(self, statement: str, entities: list,
                    relations: list, constraints: dict) -> str:
        if not statement.strip():
            return "none"

        evidence_count = 0.0
        total_checks = 0

        for entity in entities:
            entries = self.commonsense.query(entity)
            if entries:
                total_checks += 1
                reasonable = any(
                    entry.get('weight', 5) >= 3 for entry in entries
                    if 'weight' in entry
                )
                if reasonable:
                    evidence_count += 1

        cs_weight = self.commonsense.query_commonsense_weight(statement)

        if cs_weight.get('verdict') == 'reasonable' and cs_weight.get('weight', 0.5) > 0.7:
            total_checks += 1
            evidence_count += 1
        elif cs_weight.get('verdict') == 'unreasonable' and cs_weight.get('weight', 0.5) < 0.3:
            total_checks += 1
        elif cs_weight.get('verdict') == 'ambiguous' and cs_weight.get('weight', 0.5) >= 0.5:
            total_checks += 1
            evidence_count += 0.5
        else:
            total_checks += 1

        for constraint_type, constraint_list in constraints.items():
            for constraint in constraint_list:
                total_checks += 1
                if self._constraint_supports(statement, constraint):
                    evidence_count += 1

        if total_checks == 0:
            return "none"

        ratio = evidence_count / total_checks

        if ratio >= self.HARD_MATCH_FULL_THRESHOLD:
            return "full"
        elif ratio <= self.HARD_MATCH_NONE_THRESHOLD:
            return "none"
        return "partial"

    def _constraint_supports(self, statement: str, constraint: str) -> bool:
        st_lower = statement.lower()
        ct_lower = constraint.lower()
        keywords = re.findall(r'[\u4e00-\u9fff\w]+', ct_lower)
        match_count = sum(1 for kw in keywords if len(kw) >= 2 and kw in st_lower)
        if keywords:
            return match_count / len(keywords) > 0.3
        return False

    def _has_speculative_markers(self, statement: str) -> bool:
        return any(marker in statement for marker in self.SPECULATIVE_MARKERS)

    def _collect_evidence(self, statement: str, entities: list,
                          constraints: dict) -> list:
        evidence = []

        for entity in entities:
            entries = self.commonsense.query(entity)
            for entry in entries[:3]:
                rel = entry.get('rel', '?')
                target = entry.get('target', '?')
                weight = entry.get('weight', 0)
                evidence.append({
                    "source": "commonsense_cache",
                    "entry": f"{entity}-{rel}-{target}-w{weight}"
                })

        cs_weight = self.commonsense.query_commonsense_weight(statement)
        if cs_weight.get('verdict') == 'reasonable':
            evidence.append({
                "source": "commonsense_cache",
                "entry": (f"statement-{cs_weight.get('verdict', 'match')}"
                          f"-{cs_weight.get('weight', 0.5):.2f}")
            })

        for constraint_type, constraint_list in constraints.items():
            for constraint in constraint_list:
                evidence.append({
                    "source": "context_constraint",
                    "entry": f"[{constraint_type}] {constraint}"
                })

        return evidence

    def _soft_judge(self, statement: str, entities: list,
                    relations: list, constraints: dict) -> dict:
        has_speculative_language = self._has_speculative_markers(statement)
        cs_weight = self.commonsense.query_commonsense_weight(statement)

        if has_speculative_language and cs_weight.get('verdict') != 'unreasonable':
            return {
                "level": CertaintyLevel.SPECULATIVE,
                "score": round(cs_weight.get('weight', 0.6), 3),
                "evidence": [
                    {"source": "commonsense_weight_check",
                     "entry": f"{cs_weight.get('verdict','ambiguous')}_{cs_weight.get('weight',0.5)}"}
                ],
                "missing_evidence": (f"陈述'{statement[:50]}'包含推测性语言"
                                    f"且存在部分常识支撑，标记为推测"),
                "recommendation": "该陈述可推测但未证实，建议人工核实"
            }

        if self.discriminator:
            return self._adversarial_judge(statement)
        return self._similarity_judge(statement)

    def _similarity_judge(self, statement: str) -> dict:
        best_sim = 0.0
        best_concept = ""

        for domain, concepts in self.encoder.impossible_concepts.items():
            for concept in concepts:
                sim = self.encoder.semantic_similarity(statement, concept)
                if sim > best_sim:
                    best_sim = sim
                    best_concept = concept

        cs_weight = self.commonsense.query_commonsense_weight(statement)

        if best_sim > self.SIMILARITY_THRESHOLD:
            return {
                "level": CertaintyLevel.SPECULATIVE,
                "score": round(best_sim, 3),
                "evidence": [
                    {"source": "semantic_similarity",
                     "entry": f"similar_to_{best_concept}_{best_sim:.3f}"},
                    {"source": "commonsense_weight_check",
                     "entry": f"{cs_weight.get('verdict','ambiguous')}_{cs_weight.get('weight',0.5)}"}
                ],
                "missing_evidence": (f"陈述'{statement[:50]}'与已知概念'{best_concept}'"
                                    f"存在语义关联但缺乏直接证据"),
                "recommendation": "该陈述可推测但未证实，建议人工核实"
            }

        return {
            "level": CertaintyLevel.UNKNOWN,
            "score": round(best_sim, 3),
            "evidence": [],
            "missing_evidence": f"陈述'{statement[:50]}'无法在任何约束集中找到支撑",
            "recommendation": ""
        }

    def _adversarial_judge(self, statement: str) -> dict:
        result = self.discriminator.judge(statement)

        if result[0] == CertaintyLevel.SPECULATIVE and result[1] > self.SPECULATIVE_SCORE_THRESHOLD:
            return {
                "level": CertaintyLevel.SPECULATIVE,
                "score": round(result[1], 3),
                "evidence": [{"source": "adversarial_discriminator",
                              "entry": f"speculative_score_{result[1]:.3f}"}],
                "missing_evidence": (f"对抗判别器判定为合理推测"
                                    f"(score={result[1]:.3f})，但缺乏直接实证"),
                "recommendation": "该陈述可推测但未证实，建议人工核实"
            }

        return {
            "level": CertaintyLevel.UNKNOWN,
            "score": round(result[1], 3),
            "evidence": [],
            "missing_evidence": f"对抗判别器判定为不可信(score={result[1]:.3f})",
            "recommendation": ""
        }
