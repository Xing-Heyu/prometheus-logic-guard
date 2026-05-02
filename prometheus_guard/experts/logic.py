"""
experts/logic.py - Prometheus LogicGuard
NSLogicExpert: Neural-symbolic logic expert.
规则从 data/logic_rules.yaml 加载，可自由扩展。
"""
from typing import Dict, List, Optional
import os

import yaml

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

logger = get_logger("prometheus_guard.experts.logic")


class NSLogicExpert(NeuralSymbolicExpert):

    def __init__(self, encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSLogicExpert", domain="logic",
                         encoder=encoder, discriminator=discriminator)
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'logic_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception as e:
            logger.error("Logic rules load failed: %s", e)
            rules = {}
        return rules

    @property
    def time_order(self):
        return self._rules.get('time_order', {
            '昨天': -1, '前天': -2, '今天': 0, '现在': 0, '明天': 1, '后天': 2
        })

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []
        found = [(tw, self.time_order[tw]) for tw in self.time_order if tw in text_segment]
        if len(found) >= 2:
            found.sort(key=lambda x: x[1])
            for i in range(len(found)-1):
                if found[i][1] > found[i+1][1]:
                    issues.append({
                        'expert': self.name, 'domain': self.domain,
                        'problem': f"Temporal contradiction: '{found[i][0]}' before '{found[i+1][0]}'",
                        'detail': f"Time order reversed", 'confidence': 0.6,
                        'evidence': [], 'cross_domain_hint': None
                    })
        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        return f"[{self.name}] Cannot answer: {question}"

    def get_cross_domain_signals(self, text_segment: str, own_issues: List[Dict]) -> List[Dict]:
        return []
