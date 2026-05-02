"""
experts/medical.py - Prometheus LogicGuard
NSMedicalExpert: Neural-symbolic medical expert.
Rules loaded from data/medical_rules.yaml. Freely extensible.
"""
from typing import Dict, List, Optional
import os
import yaml

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

_m_logger = get_logger("prometheus_guard.experts.medical")


class NSMedicalExpert(NeuralSymbolicExpert):

    def __init__(self, encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSMedicalExpert", domain="medical",
                         encoder=encoder, discriminator=discriminator)
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'medical_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception:
            _m_logger.warning("[NSMedicalExpert] Failed to load medical_rules.yaml", exc_info=True)
            rules = {}
        return rules

    @property
    def impossible_treatments(self) -> dict:
        return self._rules.get('impossible_treatments', {})

    @property
    def contradictory_pairs(self) -> dict:
        return self._rules.get('contradictory_drug_interactions', {})

    @property
    def impossible_recovery_claims(self) -> list:
        return self._rules.get('impossible_recovery_claims', [])

    @property
    def physical_impossibilities(self) -> list:
        return self._rules.get('physical_impossibilities', [])

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []

        for claim in self.impossible_recovery_claims:
            if claim in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Medically impossible claim: '{claim}'",
                    'detail': f"The claim '{claim}' contradicts established medical knowledge",
                    'confidence': 0.85,
                    'evidence': ['Medical common sense'],
                    'cross_domain_hint': None
                })

        for condition, treatments in self.impossible_treatments.items():
            if condition in text_segment:
                for treatment in treatments:
                    if treatment in text_segment:
                        issues.append({
                            'expert': self.name,
                            'domain': self.domain,
                            'problem': f"Medical contradiction: '{condition}' cannot be treated with '{treatment}'",
                            'detail': f"'{condition}' and '{treatment}' are medically incompatible",
                            'confidence': 0.80,
                            'evidence': ['Medical common sense'],
                            'cross_domain_hint': None
                        })

        for impossible in self.physical_impossibilities:
            if impossible in text_segment:
                issues.append({
                    'expert': self.name,
                    'domain': self.domain,
                    'problem': f"Medically impossible scenario: '{impossible}'",
                    'detail': f"'{impossible}' is anatomically or physiologically impossible",
                    'confidence': 0.90,
                    'evidence': ['Medical common sense'],
                    'cross_domain_hint': None
                })

        for drug_a, interactions in self.contradictory_pairs.items():
            if drug_a in text_segment:
                for drug_b in interactions:
                    if drug_b in text_segment:
                        issues.append({
                            'expert': self.name,
                            'domain': self.domain,
                            'problem': f"Dangerous drug interaction: '{drug_a}' and '{drug_b}'",
                            'detail': f"'{drug_a}' and '{drug_b}' have contradictory/contraindicated interactions",
                            'confidence': 0.75,
                            'evidence': ['Medical common sense'],
                            'cross_domain_hint': None
                        })

        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        return f"[{self.name}] Medical knowledge query: {question}"

    def get_cross_domain_signals(self, text_segment: str,
                                  own_issues: List[Dict]) -> List[Dict]:
        signals = []
        for issue in own_issues:
            problem = issue.get('problem', '')
            if any(kw in text_segment for kw in ['死亡', '伤', 'death', 'injury', 'kill']):
                signals.append({
                    'target_expert': 'NSLegalExpert',
                    'signal_type': 'legal_medical_intersection',
                    'question': f"Legal implications of medical claim: {problem}",
                    'reason': 'Medical claims may have legal implications'
                })
        return signals
