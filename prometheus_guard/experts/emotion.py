"""
experts/emotion.py - Prometheus LogicGuard
NSEmotionExpert: Neural-symbolic emotion expert.
规则从 data/emotion_rules.yaml 加载，可自由扩展。
"""
from typing import Dict, List, Optional
import os

import yaml

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

logger = get_logger("prometheus_guard.experts.emotion")


class NSEmotionExpert(NeuralSymbolicExpert):

    def __init__(self, encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSEmotionExpert", domain="emotion",
                         encoder=encoder, discriminator=discriminator)
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'emotion_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception as e:
            logger.error("Emotion rules load failed: %s", e)
            rules = {}
        return rules

    @property
    def contradictory(self):
        return self._rules.get('contradictory_emotions', {
            '喜欢': ['讨厌', '恨'], '讨厌': ['喜欢', '爱'],
            '开心': ['难过', '伤心'], '难过': ['开心', '高兴'],
            '爱': ['恨', '讨厌'], '恨': ['爱', '喜欢'],
        })

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []
        found = [e for e in self.contradictory if e in text_segment]
        if len(found) >= 2:
            for i in range(len(found)):
                for j in range(i+1, len(found)):
                    if found[j] in self.contradictory.get(found[i], []):
                        issues.append({
                            'expert': self.name, 'domain': self.domain,
                            'problem': f"Emotional contradiction: '{found[i]}' and '{found[j]}'",
                            'detail': f"'{found[i]}' and '{found[j]}' are contradictory",
                            'confidence': 0.7, 'evidence': [], 'cross_domain_hint': None
                        })
        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        return f"[{self.name}] Cannot answer: {question}"

    def get_cross_domain_signals(self, text_segment: str, own_issues: List[Dict]) -> List[Dict]:
        return []
