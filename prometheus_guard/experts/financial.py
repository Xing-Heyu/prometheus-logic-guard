"""
experts/financial.py - Prometheus LogicGuard
NSFinancialExpert: Neural-symbolic financial expert.
Rules loaded from data/financial_rules.yaml. Freely extensible.
"""
from typing import Dict, List, Optional
import os
import yaml

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

_f_logger = get_logger("prometheus_guard.experts.financial")


class NSFinancialExpert(NeuralSymbolicExpert):

    def __init__(self, encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSFinancialExpert", domain="financial",
                         encoder=encoder, discriminator=discriminator)
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'financial_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception:
            _f_logger.warning("[NSFinancialExpert] Failed to load financial_rules.yaml", exc_info=True)
            rules = {}
        return rules

    @property
    def impossible_claims(self) -> list:
        return self._rules.get('impossible_financial_claims', [])

    @property
    def contradictory_claims(self) -> list:
        return self._rules.get('contradictory_financial_claims', [])

    @property
    def violation_patterns(self) -> list:
        return self._rules.get('violation_patterns', [])

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []

        for claim in self.impossible_claims:
            if claim in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Financially impossible: '{claim}'",
                    'detail': f"The claim '{claim}' contradicts fundamental financial principles",
                    'confidence': 0.82,
                    'evidence': ['Financial common sense'],
                    'cross_domain_hint': None
                })

        for claim in self.contradictory_claims:
            if claim in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Financial contradiction: '{claim}'",
                    'detail': f"The claim '{claim}' is financially contradictory",
                    'confidence': 0.78,
                    'evidence': ['Financial common sense'],
                    'cross_domain_hint': None
                })

        for pattern in self.violation_patterns:
            kw_a = pattern.get('keyword_a', '')
            kw_b = pattern.get('keyword_b', '')
            if kw_a and kw_b and kw_a in text_segment and kw_b in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Financial inconsistency: '{kw_a}' conflicts with '{kw_b}'",
                    'detail': pattern.get('detail', f"'{kw_a}' and '{kw_b}' are financially inconsistent"),
                    'confidence': pattern.get('confidence', 0.72),
                    'evidence': ['Financial common sense'],
                    'cross_domain_hint': None
                })

        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        return f"[{self.name}] Financial knowledge query: {question}"

    def get_cross_domain_signals(self, text_segment: str,
                                  own_issues: List[Dict]) -> List[Dict]:
        signals = []
        for issue in own_issues:
            problem = issue.get('problem', '')
            if any(kw in text_segment for kw in ['fraud', 'scam', 'illegal', '诈骗', '违法']):
                signals.append({
                    'target_expert': 'NSLegalExpert',
                    'signal_type': 'legal_financial_intersection',
                    'question': f"Legal implications of financial claim: {problem}",
                    'reason': 'Financial claims may involve legal violations'
                })
        return signals
