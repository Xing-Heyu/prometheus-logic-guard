"""
experts/physics.py - Prometheus LogicGuard
NSPhysicsExpert: Neural-symbolic physics expert.
规则从 data/physics_rules.yaml 加载，可自由扩展。
"""
from typing import Dict, List, Optional
import logging
import os
import re

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='jieba')
import yaml
import jieba
jieba.setLogLevel(logging.ERROR)

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.commonsense import CommonSenseQuerier, LocalCommonSenseKB
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

logger = get_logger("prometheus_guard.experts.physics")


class NSPhysicsExpert(NeuralSymbolicExpert):

    def __init__(self, querier: Optional[CommonSenseQuerier] = None,
                 commonsense: Optional[LocalCommonSenseKB] = None,
                 encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSPhysicsExpert", domain="physical",
                         encoder=encoder, discriminator=discriminator)
        self.commonsense = commonsense or LocalCommonSenseKB()
        self.querier = querier or CommonSenseQuerier(self.commonsense)
        self._rules = self._load_rules()

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'physics_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception as e:
            logger.error("Physics rules load failed: %s", e)
            rules = {}

        self.action_verbs = set(rules.get('action_verbs', [
            '吃', '喝', '飞', '游', '走', '跑', '烧', '冰冻',
            '燃烧', '着火', '用来', '用', '吃了', '喝了',
            '是一种', '是', '步行', '融化',
        ]))
        self.verb_normalize = rules.get('verb_normalize', {
            '吃了': '吃', '喝了': '喝', '用了': '用',
            '用': '用来', '位于': '在', '属于': '在',
            '是一种': '是', '步行': '走', '融化': '冰冻',
        })
        return rules

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []
        checked = set()
        for verb in sorted(self.action_verbs, key=len, reverse=True):
            if verb in text_segment:
                normalized = self.verb_normalize.get(verb, verb)
                parts = text_segment.split(verb, 1)
                if len(parts) == 2:
                    left, right = parts[0].strip(), parts[1].strip()
                    subject = self._find_entity(left)
                    obj = self._find_entity(right)
                    if subject and obj and subject != obj:
                        key = (subject, normalized, obj)
                        if key not in checked:
                            checked.add(key)
                            result = self.querier.query_commonsense(subject, normalized, obj)
                            if result['violates_commonsense']:
                                issues.append({
                                    'expert': self.name, 'domain': self.domain,
                                    'problem': f"{subject} {normalized} {obj}",
                                    'detail': result['explanation'],
                                    'confidence': result['confidence'],
                                    'evidence': result['evidence'],
                                    'cross_domain_hint': self._detect_cross_domain(subject, normalized, obj, text_segment)
                                })
                            for parent in self._get_parents(subject):
                                pkey = (parent, normalized, obj)
                                if pkey not in checked:
                                    checked.add(pkey)
                                    result = self.querier.query_commonsense(parent, normalized, obj)
                                    if result['violates_commonsense']:
                                        issues.append({
                                            'expert': self.name, 'domain': self.domain,
                                            'problem': f"{subject}({parent}) {normalized} {obj}",
                                            'detail': f"[Inherited] {result['explanation']}",
                                            'confidence': result['confidence'] * 0.9,
                                            'evidence': result['evidence'],
                                            'cross_domain_hint': self._detect_cross_domain(subject, normalized, obj, text_segment)
                                        })
        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        if '速度' in question or '多快' in question:
            if '步行' in question or '走路' in question:
                return "Human walking speed is approximately 5 km/h"
            if '跑' in question:
                return "Human running speed is approximately 10-15 km/h"
            if '飞' in question:
                return "Commercial flight speed is approximately 800-900 km/h"
            return "Speed data not available"
        if '燃烧' in question or '着火' in question:
            if '水' in question: return "Water cannot burn"
            if '冰' in question: return "Ice cannot burn"
            return "Combustion data not available"
        if '融化' in question:
            if '冰' in question: return "Ice melts when heated above 0C"
            if '石头' in question: return "Stone does not melt at normal temperatures"
            return "Melting data not available"
        return f"[{self.name}] Cannot answer: {question}"

    def get_cross_domain_signals(self, text_segment: str, own_issues: List[Dict]) -> List[Dict]:
        signals = []
        for issue in own_issues:
            hint = issue.get('cross_domain_hint')
            if hint and hint.startswith('geography:'):
                signals.append({
                    'target_expert': 'NSGeographyExpert',
                    'signal_type': 'distance_query',
                    'question': f"Please check distance between locations: {text_segment}",
                    'reason': f"Physical motion across geographic locations: {issue['problem']}"
                })
        return signals

    def _detect_cross_domain(self, subject, verb, obj, text):
        geo_kw = self._rules.get('cross_domain', {}).get('geographic_keywords',
            ['北京', '上海', '纽约', '东京', '伦敦', '巴黎'])
        motion_kw = self._rules.get('cross_domain', {}).get('motion_keywords',
            ['走', '跑', '步行', '飞', '游', '出发', '到达'])
        if any(k in text for k in geo_kw) and any(k in text for k in motion_kw):
            return "geography:distance_check"
        return None

    def _find_entity(self, text):
        import jieba
        kb = self._rules.get('entity_kb',
            ['火', '火焰', '水', '冰', '太阳', '月亮', '石头', '铁',
             '冰箱', '苹果', '人', '鱼', '鸟', '汽车', '刀', '空气', '雪山', '闪电'])
        for ent in kb:
            if ent in text:
                return ent
        words = list(jieba.cut(text))
        for w in reversed(words):
            if len(w) >= 2 and w.strip():
                return w
        return None

    def _get_parents(self, entity):
        entries = self.querier.kb.query(head=entity, relation='IsA')
        return [e.tail for e in entries]
