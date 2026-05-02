"""
reflection.py - Prometheus LogicGuard
ReflectionLoop: Reflexion 借鉴的 生成→评估→反思 三阶段循环。
用于 CertaintyGrader 处理 Speculative 模糊地带。
"""
import re
from typing import Dict, List

from prometheus_guard.encoder import SemanticEncoder
from prometheus_guard.commonsense import CommonsenseKB
from prometheus_guard.signals import CertaintyLevel


class ReflectionLoop:
    """
    借鉴 Reflexion 的生成→评估→反思循环
    用于 CertaintyGrader 处理 Speculative 模糊地带
    """

    def __init__(self, encoder: SemanticEncoder, commonsense_kb: CommonsenseKB):
        self.encoder = encoder
        self.commonsense = commonsense_kb
        self.max_rounds = 3

    def reflect(self, statement: str, initial_judgment: dict) -> dict:
        """
        对模糊陈述进行反思验证
        返回最终判定和反思链
        """
        reflection_chain = []
        current_statement = statement

        for round_num in range(self.max_rounds):
            premises = self._extract_premises(current_statement)

            if not premises:
                reflection_chain.append({
                    "round": round_num + 1,
                    "premise_check": [],
                    "conclusion": "无法从陈述中提取可验证的前提"
                })
                continue

            premise_results = []
            for p in premises:
                found = self._verify_premise(p)
                premise_results.append({
                    "premise": p,
                    "supported": found is not None,
                    "evidence": found
                })

            supported_count = sum(1 for p in premise_results if p["supported"])
            total_count = len(premise_results)

            if total_count > 0 and supported_count == total_count:
                return {
                    "final_judgment": "Verified",
                    "confidence": 0.85 + (0.05 * round_num),
                    "reflection_chain": reflection_chain
                }
            elif total_count > 0 and supported_count == 0:
                return {
                    "final_judgment": "Unknown",
                    "confidence": 0.9,
                    "reflection_chain": reflection_chain
                }

            reflection_chain.append({
                "round": round_num + 1,
                "premise_check": premise_results,
                "conclusion": f"前提验证：{supported_count}/{total_count} 可支撑"
            })

            unsupported_premises = [p["premise"] for p in premise_results if not p["supported"]]
            if unsupported_premises:
                current_statement = f"假设 {', '.join(unsupported_premises)} 成立，那么 {statement}"

        partial_support = sum(
            1 for rc in reflection_chain
            for p in rc.get("premise_check", [])
            if p.get("supported")
        )
        total_checked = sum(
            len(rc.get("premise_check", [])) for rc in reflection_chain
        )
        adjusted_confidence = 0.5 + (0.05 * partial_support) if total_checked > 0 else 0.5

        return {
            "final_judgment": "Speculative",
            "confidence": min(adjusted_confidence, 0.79),
            "reflection_chain": reflection_chain
        }

    def _extract_premises(self, statement: str) -> list:
        """
        从陈述中提取前提假设。
        识别条件句、因果句、假设句中的前提部分。
        """
        premises = []

        patterns = [
            (re.compile(r'如果(.+?)(?:那么|则|就|会)(.+)'), 'conditional'),
            (re.compile(r'因为(.+?)(?:所以|因此|于是)(.+)'), 'causal'),
            (re.compile(r'假设(.+?)(?:那么|则|就)(.+)'), 'hypothetical'),
            (re.compile(r'当(.+?)时(.+)'), 'temporal'),
            (re.compile(r'由于(.+?)(?:所以|因此|于是|导致)(.+)'), 'causal'),
            (re.compile(r'既然(.+?)(?:那么|就)(.+)'), 'conditional'),
            (re.compile(r'只要(.+?)(?:就|便|那么)(.+)'), 'conditional'),
            (re.compile(r'除非(.+?)否则(.+)'), 'conditional'),
            (re.compile(r'根据(.+?)(?:可以|能够|应该|必然)(.+)'), 'definitional'),
        ]

        for pattern, ptype in patterns:
            matches = pattern.findall(statement)
            for m in matches:
                premise = m[0].strip()
                if premise and len(premise) >= 2:
                    norm = self._normalize_premise(premise)
                    if norm and norm not in premises:
                        premises.append(norm)

        if not premises:
            noun_phrases = re.findall(
                r'[\u4e00-\u9fff\w]{2,}(?:的[\u4e00-\u9fff\w]{2,})*',
                statement
            )
            for phrase in noun_phrases[:3]:
                clean = phrase.strip()
                if clean and len(clean) >= 2 and clean not in premises:
                    premises.append(clean)

        return premises

    def _normalize_premise(self, premise: str) -> str:
        stop_start = {'的', '了', '是', '在', '有', '和', '与', '也', '都'}
        words = re.findall(r'[\u4e00-\u9fff\w]+', premise)
        if not words:
            return ""
        filtered = [w for w in words if w not in stop_start]
        return "".join(filtered) if filtered else ""

    def _verify_premise(self, premise: str) -> dict:
        """
        在常识库和语义空间中验证一个前提。
        返回证据 dict 或 None（未找到支撑）。
        """
        cs_result = self.commonsense.query_commonsense_weight(premise)
        if cs_result.get('verdict') == 'reasonable' and cs_result.get('weight', 0) > 0.6:
            return {
                "source": "commonsense_kb",
                "weight": cs_result.get('weight', 0),
                "evidence": cs_result.get('source', ''),
                "verdict": cs_result.get('verdict', '')
            }

        for domain, concepts in self.encoder.impossible_concepts.items():
            for concept in concepts:
                sim = self.encoder.semantic_similarity(premise, concept)
                if sim > 0.5:
                    return {
                        "source": "semantic_space",
                        "similarity": sim,
                        "related_concept": concept
                    }

        cs_direct = self.commonsense.query(premise)
        if cs_direct:
            return {
                "source": "commonsense_cache",
                "relations": cs_direct[:3]
            }

        return None
