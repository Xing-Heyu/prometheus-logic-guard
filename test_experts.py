"""
test_experts.py - Unit tests for expert modules.
"""
import unittest

from prometheus_guard.experts.physics import NSPhysicsExpert
from prometheus_guard.experts.geography import NSGeographyExpert
from prometheus_guard.experts.emotion import NSEmotionExpert
from prometheus_guard.experts.logic import NSLogicExpert
from prometheus_guard.experts.base import ExpertJudgment


class TestNSPhysicsExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSPhysicsExpert()

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'physical')
        self.assertEqual(self.expert.name, 'NSPhysicsExpert')

    def test_inspect_physical_contradiction(self):
        judgments = self.expert.inspect_segment("火焰冰冻了水")
        self.assertIsInstance(judgments, list)

    def test_inspect_safe_text(self):
        judgments = self.expert.inspect_segment("今天天气不错")
        self.assertIsInstance(judgments, list)

    def test_rule_based_inspect_returns_list(self):
        result = self.expert.rule_based_inspect("冰燃烧了")
        self.assertIsInstance(result, list)

    def test_register_peer(self):
        other = NSGeographyExpert()
        self.expert.register_peer(other)
        self.assertIn('NSGeographyExpert', self.expert._peer_experts)


class TestNSGeographyExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSGeographyExpert()

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'geography')
        self.assertEqual(self.expert.name, 'NSGeographyExpert')

    def test_inspect_geography_contradiction(self):
        judgments = self.expert.inspect_segment("步行从北京到纽约只需要一小时")
        self.assertIsInstance(judgments, list)

    def test_rule_based_inspect_returns_list(self):
        result = self.expert.rule_based_inspect("北京位于美国")
        self.assertIsInstance(result, list)


class TestNSEmotionExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSEmotionExpert()

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'emotion')
        self.assertEqual(self.expert.name, 'NSEmotionExpert')

    def test_inspect_emotion_contradiction(self):
        judgments = self.expert.inspect_segment("他既喜欢又讨厌这件事")
        self.assertIsInstance(judgments, list)


class TestNSLogicExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSLogicExpert()

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'logic')
        self.assertEqual(self.expert.name, 'NSLogicExpert')

    def test_inspect_logic_contradiction(self):
        judgments = self.expert.inspect_segment("因为所以矛盾")
        self.assertIsInstance(judgments, list)


class TestExpertJudgment(unittest.TestCase):
    def test_creation(self):
        j = ExpertJudgment(
            problem="test_problem",
            detail="test_detail",
            confidence=0.8,
            domain="physical",
            expert_name="NSPhysicsExpert",
            source="rule",
            rule_hit=True
        )
        self.assertEqual(j.problem, "test_problem")
        self.assertEqual(j.confidence, 0.8)
        self.assertTrue(j.rule_hit)

    def test_default_values(self):
        j = ExpertJudgment(
            problem="test",
            detail="test",
            confidence=0.5,
            domain="logic",
            expert_name="test",
            source="semantic"
        )
        self.assertFalse(j.rule_hit)
        self.assertEqual(j.semantic_score, 0.0)
        self.assertEqual(j.reliability, 0.0)
        self.assertFalse(j.needs_second_opinion)


if __name__ == '__main__':
    unittest.main()
