"""
experts/legal.py - Prometheus LogicGuard
NSLegalExpert: Neural-symbolic legal expert.
Rules loaded from data/legal_rules.yaml. Freely extensible.
"""
from typing import Dict, List, Optional
import os
import yaml

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

_l_logger = get_logger("prometheus_guard.experts.legal")


class NSLegalExpert(NeuralSymbolicExpert):

    def __init__(self, encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSLegalExpert", domain="legal",
                         encoder=encoder, discriminator=discriminator)
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'legal_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception:
            _l_logger.warning("[NSLegalExpert] Failed to load legal_rules.yaml", exc_info=True)
            rules = {}
        return rules

    @property
    def impossible_scenarios(self) -> list:
        return self._rules.get('impossible_legal_scenarios', [])

    @property
    def contradictory_claims(self) -> list:
        return self._rules.get('contradictory_legal_claims', [])

    @property
    def contradiction_patterns(self) -> list:
        return self._rules.get('contradiction_patterns', [])

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []

        for scenario in self.impossible_scenarios:
            if scenario in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Legally impossible: '{scenario}'",
                    'detail': f"The scenario '{scenario}' is impossible under known legal systems",
                    'confidence': 0.82,
                    'evidence': ['Legal common sense'],
                    'cross_domain_hint': None
                })

        for claim in self.contradictory_claims:
            if claim in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Legal contradiction: '{claim}'",
                    'detail': f"The claim '{claim}' contradicts fundamental legal principles",
                    'confidence': 0.78,
                    'evidence': ['Legal common sense'],
                    'cross_domain_hint': None
                })

        for pattern in self.contradiction_patterns:
            kw_a = pattern.get('keyword_a', '')
            kw_b = pattern.get('keyword_b', '')
            if kw_a and kw_b and kw_a in text_segment and kw_b in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Legal inconsistency: '{kw_a}' conflicts with '{kw_b}'",
                    'detail': pattern.get('detail', f"'{kw_a}' and '{kw_b}' are legally inconsistent"),
                    'confidence': pattern.get('confidence', 0.70),
                    'evidence': ['Legal common sense'],
                    'cross_domain_hint': None
                })

        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        return f"[{self.name}] Legal knowledge query: {question}"

    def get_cross_domain_signals(self, text_segment: str,
                                  own_issues: List[Dict]) -> List[Dict]:
        return []
