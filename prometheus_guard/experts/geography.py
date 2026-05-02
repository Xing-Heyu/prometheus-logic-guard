"""
experts/geography.py - Prometheus LogicGuard
NSGeographyExpert: Neural-symbolic geography expert.
规则从 data/geography_rules.yaml 加载，可自由扩展。
"""
from typing import Dict, List, Optional
import os
import re

import yaml

from prometheus_guard.experts.base import NeuralSymbolicExpert
from prometheus_guard.encoder import SemanticEncoder, Discriminator
from prometheus_guard.logger import get_logger

logger = get_logger("prometheus_guard.experts.geography")


class LocationConflictRule:
    """Rule: detect location conflicts (e.g., being in two cities simultaneously)."""

    def __init__(self, cities: list = None):
        self.cities = cities or ['北京', '上海', '纽约', '东京', '伦敦', '巴黎',
                                  '中国', '美国', '日本', '英国', '法国']

    def check(self, text: str) -> List[Dict]:
        issues = []
        found = list({c for c in self.cities if c in text})
        if len(found) >= 2:
            if '在' in text or '位于' in text:
                for i in range(len(found)):
                    for j in range(i + 1, len(found)):
                        issues.append({
                            '问题描述': f"Location conflict: {found[i]} and {found[j]}",
                            '详细说明': f"Cannot be in both {found[i]} and {found[j]} simultaneously",
                            '问题类型': '位置冲突',
                        })
        return issues

    def check_text(self, text: str) -> List[Dict]:
        return self.check(text)


class RuleEngine:
    """Simple rule engine."""
    def __init__(self):
        self.rules = []

    def add_rule(self, rule):
        self.rules.append(rule)

    def check_text(self, text: str) -> List[Dict]:
        issues = []
        for rule in self.rules:
            issues.extend(rule.check_text(text))
        return issues


class NSGeographyExpert(NeuralSymbolicExpert):

    def __init__(self, encoder: Optional[SemanticEncoder] = None,
                 discriminator: Optional[Discriminator] = None):
        super().__init__(name="NSGeographyExpert", domain="geography",
                         encoder=encoder, discriminator=discriminator)
        self._rules = self._load_rules()
        self.DISTANCE_DB = self._build_distance_db()
        self._city_set = set(self._rules.get('cities', ['北京', '上海', '纽约', '东京', '伦敦', '巴黎']))
        self._location_kw_set = set(self._rules.get('location_keywords',
            ['北京', '上海', '纽约', '东京', '伦敦', '巴黎']))
        self.rule_engine = RuleEngine()
        self.rule_engine.add_rule(LocationConflictRule(
            self._rules.get('cities', ['北京', '上海', '纽约', '东京', '伦敦', '巴黎'])
        ))

    def _load_rules(self) -> dict:
        rules_path = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                   'data', 'geography_rules.yaml')
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                rules = yaml.safe_load(f)
        except Exception as e:
            logger.error("Geography rules load failed: %s", e)
            rules = {}
        return rules

    def _build_distance_db(self) -> dict:
        db = {}
        distance_entries = self._rules.get('distance_db', [])
        for entry in distance_entries:
            if len(entry) == 3:
                c1, c2, dist = entry
                db[(c1, c2)] = dist
                db[(c2, c1)] = dist
        return db

    def rule_based_inspect(self, text_segment: str) -> List[Dict]:
        issues = []
        hard_issues = self.rule_engine.check_text(text_segment)
        for issue in hard_issues:
            issues.append({
                'expert': self.name, 'domain': self.domain,
                'problem': issue.get('问题描述', issue.get('problem', '')),
                'detail': issue.get('详细说明', issue.get('detail', '')),
                'confidence': 1.0, 'evidence': [],
                'cross_domain_hint': self._detect_cross_domain(text_segment)
            })

        location_keywords = self._rules.get('location_keywords',
            ['北京', '上海', '纽约', '东京', '伦敦', '巴黎'])
        motion_keywords = self._rules.get('motion_keywords',
            ['在', '从', '到', '位于', '出发', '到达', '步行', '走', '跑'])
        found_locations = [loc for loc in self._location_kw_set if loc in text_segment]
        found_motions = [m for m in motion_keywords if m in text_segment]

        if len(found_locations) >= 2:
            for i in range(len(found_locations)):
                for j in range(i + 1, len(found_locations)):
                    dist = self._get_distance(found_locations[i], found_locations[j])
                    long_threshold = self._rules.get('long_distance_threshold', 500)
                    if dist and dist > long_threshold and found_motions:
                        issues.append({
                            'expert': self.name, 'domain': self.domain,
                            'problem': f"Cross-location: {found_locations[i]} and {found_locations[j]} ({dist}km)",
                            'detail': f"Subject at both {found_locations[i]} and {found_locations[j]}, {dist}km apart",
                            'confidence': 0.8, 'evidence': [],
                            'cross_domain_hint': 'physics:speed_check'
                        })
        return issues

    def answer_query(self, question: str, asker: str = "") -> str:
        cities = ['北京', '上海', '纽约', '东京', '伦敦', '巴黎']
        found = [c for c in cities if c in question]
        if '距离' in question or '多远' in question:
            if len(found) >= 2:
                dist = self._get_distance(found[0], found[1])
                if dist: return f"Distance between {found[0]} and {found[1]} is approximately {dist} km"
            return "Distance data not available"
        return f"[{self.name}] Cannot answer: {question}"

    def get_cross_domain_signals(self, text_segment: str, own_issues: List[Dict]) -> List[Dict]:
        signals = []
        cross_config = self._rules.get('cross_domain', {})
        cities = cross_config.get('cities', ['北京', '上海', '纽约', '东京', '伦敦', '巴黎'])
        motion_words = cross_config.get('motion_words', ['走', '跑', '步行', '飞', '游', '出发', '到达', '去', '到'])
        found_cities = [c for c in cities if c in text_segment]
        found_motion = [m for m in motion_words if m in text_segment]
        if len(found_cities) >= 2 and found_motion:
            signals.append({
                'target_expert': 'NSPhysicsExpert',
                'signal_type': 'speed_feasibility',
                'question': f"Is it feasible to travel from {found_cities[0]} to {found_cities[1]} by {found_motion}?",
                'reason': f"Cross-city motion: {', '.join(found_cities)}"
            })
        for issue in own_issues:
            if issue.get('cross_domain_hint') == 'physics:speed_check':
                signals.append({
                    'target_expert': 'NSPhysicsExpert',
                    'signal_type': 'speed_feasibility',
                    'question': f"Verify speed feasibility for long-distance travel: {text_segment}",
                    'reason': f"Geography detected long-distance: {issue['problem']}"
                })
        return signals

    def _detect_cross_domain(self, text):
        cross_config = self._rules.get('cross_domain', {})
        cities = cross_config.get('cities', ['北京', '上海', '纽约', '东京', '伦敦', '巴黎'])
        motion_words = cross_config.get('motion_words', ['走', '跑', '步行', '飞', '游', '出发', '到达'])
        if any(c in text for c in cities) and any(m in text for m in motion_words):
            return 'physics:speed_check'
        return None

    def _get_distance(self, c1, c2):
        key = (c1, c2)
        if key in self.DISTANCE_DB: return self.DISTANCE_DB[key]
        key = (c2, c1)
        if key in self.DISTANCE_DB: return self.DISTANCE_DB[key]
        return None
