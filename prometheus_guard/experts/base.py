"""
experts/base.py - Prometheus LogicGuard
NeuralSymbolicExpert base class and ExpertJudgment.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from prometheus_guard.encoder import SemanticEncoder, Discriminator


@dataclass
class ExpertJudgment:
    """Expert judgment result."""
    problem: str
    detail: str
    confidence: float
    domain: str
    expert_name: str
    source: str
    rule_hit: bool = False
    semantic_score: float = 0.0
    reliability: float = 0.0
    needs_second_opinion: bool = False
    discrimination_reason: str = ""
    review_trace: List[str] = field(default_factory=list)


class NeuralSymbolicExpert(ABC):
    """Neural-symbolic expert base: rule engine + semantic engine + discriminator."""

    def __init__(self, name: str, domain: str,
                 encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        self.name = name
        self.domain = domain
        self.semantic_encoder = encoder or SemanticEncoder()
        self.discriminator = discriminator or Discriminator()
        self._peer_experts: Dict[str, 'NeuralSymbolicExpert'] = {}
        self._communication_log: List[Dict] = []
        self._judgment_trace: List[Dict] = []

    def register_peer(self, expert: 'NeuralSymbolicExpert'):
        self._peer_experts[expert.name] = expert

    def query_other_expert(self, expert_name: str, question: str,
                           round_num: int = 0) -> Optional[str]:
        if expert_name not in self._peer_experts:
            return f"[Error] Expert '{expert_name}' not found"
        target = self._peer_experts[expert_name]
        answer = target.answer_query(question, self.name)
        self._communication_log.append({
            'round': round_num, 'sender': self.name,
            'receiver': expert_name, 'question': question, 'answer': answer
        })
        return answer

    @abstractmethod
    def answer_query(self, question: str, asker: str = "") -> str:
        pass

    @abstractmethod
    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        pass

    @abstractmethod
    def get_cross_domain_signals(self, text_segment: str,
                                  own_issues: List[Dict]) -> List[Dict]:
        pass

    def inspect_segment(self, text_segment: str,
                        debug: bool = False) -> List[ExpertJudgment]:
        judgments = []
        rule_issues = self.rule_based_inspect(text_segment)
        for issue in rule_issues:
            judgment = ExpertJudgment(
                problem=issue.get('problem', ''),
                detail=issue.get('detail', ''),
                confidence=issue.get('confidence', 0.7),
                domain=self.domain, expert_name=self.name,
                source='rule', rule_hit=True, semantic_score=0.0,
                review_trace=['Rule-based detection']
            )
            disc_result = self._apply_discriminator(judgment, text_segment, issue)
            judgment.reliability = disc_result['reliability']
            judgment.needs_second_opinion = disc_result['needs_second_opinion']
            judgment.discrimination_reason = disc_result['reason']
            judgment.review_trace.append(f"Discriminator: {disc_result['reason']}")
            judgments.append(judgment)

        if not rule_issues:
            is_conflict, sim_score, matched_concept = \
                self.semantic_encoder.check_semantic_conflict(text_segment, self.domain)
            if is_conflict:
                judgment = ExpertJudgment(
                    problem=f"[Semantic] Possible commonsense conflict: {text_segment}",
                    detail=f"Semantically similar to impossible scenario: '{matched_concept}' (similarity={sim_score:.3f})",
                    confidence=min(sim_score * 2, 0.7),
                    domain=self.domain, expert_name=self.name,
                    source='semantic', rule_hit=False, semantic_score=sim_score,
                    review_trace=[f'Semantic detection: sim={sim_score:.3f}, concept="{matched_concept}"']
                )
                disc_result = self._apply_discriminator(judgment, text_segment, {})
                judgment.reliability = disc_result['reliability']
                judgment.needs_second_opinion = disc_result['needs_second_opinion']
                judgment.discrimination_reason = disc_result['reason']
                judgment.review_trace.append(f"Discriminator: {disc_result['reason']}")
                judgments.append(judgment)

        if debug:
            for judgment in judgments:
                self._judgment_trace.append({
                    'expert': self.name, 'text': text_segment,
                    'source': judgment.source, 'confidence': judgment.confidence,
                    'reliability': judgment.reliability,
                    'needs_second_opinion': judgment.needs_second_opinion,
                })
        return judgments

    def _apply_discriminator(self, judgment: ExpertJudgment,
                              text: str, issue: Dict) -> Dict:
        features = {
            'rule_hit': judgment.rule_hit,
            'semantic_score': judgment.semantic_score,
            'context_richness': min(len(text) / 50.0, 1.0),
            'cross_domain_signal': bool(issue.get('cross_domain_hint')),
            'initial_confidence': judgment.confidence,
        }
        return self.discriminator.judge(features)

    def get_judgment_trace(self) -> List[Dict]:
        return self._judgment_trace

    def clear_trace(self):
        self._judgment_trace = []
        self._communication_log = []
