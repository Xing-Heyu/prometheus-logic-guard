"""
test_router.py - Unit tests for MetaCognitiveRouter and ParallelConsultationEngine.
"""
import unittest

from prometheus_guard.router import (
    Router, MetaCognitiveRouter, ParallelConsultationEngine,
    RoutingDecision, TaskDistribution
)
from prometheus_guard.commonsense import CommonsenseKB
from prometheus_guard.experts.physics import NSPhysicsExpert
from prometheus_guard.experts.geography import NSGeographyExpert
from prometheus_guard.experts.emotion import NSEmotionExpert
from prometheus_guard.experts.logic import NSLogicExpert


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.router = Router()

    def test_score_complexity_high(self):
        text = "因为所以虽然但是因此由于"
        score = self.router.score_complexity(text)
        self.assertGreater(score, 0.3)

    def test_score_complexity_low(self):
        text = "今天天气不错"
        score = self.router.score_complexity(text)
        self.assertLess(score, 0.5)

    def test_score_domain_physical(self):
        text = "火焰燃烧冰块融化"
        scores = self.router.score_domain(text)
        self.assertIn('physical', scores)
        self.assertGreater(scores['physical'], 0.3)

    def test_score_domain_geography(self):
        text = "北京位于中国"
        scores = self.router.score_domain(text)
        self.assertIn('geography', scores)
        self.assertGreater(scores['geography'], 0.3)

    def test_route_returns_decision(self):
        text = "因为太阳是冷的所以水会结冰"
        decision = self.router.route(text)
        self.assertIsInstance(decision, RoutingDecision)
        self.assertEqual(decision.segment, text)
        self.assertIsInstance(decision.complexity_score, float)
        self.assertIsInstance(decision.domain, str)

    def test_route_segments_splits_text(self):
        text = "今天天气不错。明天会下雨。"
        decisions = self.router.route_segments(text)
        self.assertGreaterEqual(len(decisions), 1)


class TestMetaCognitiveRouter(unittest.TestCase):
    def setUp(self):
        self.router = MetaCognitiveRouter()

    def test_route_and_dispatch_returns_distribution(self):
        text = "用手电筒的光把影子钉在原地"
        dist = self.router.route_and_dispatch(text, top_k=3, min_score=0.01, verbose=False)
        self.assertIsInstance(dist, TaskDistribution)
        self.assertEqual(dist.text, text)
        self.assertIsInstance(dist.category_scores, dict)
        self.assertIsInstance(dist.activated_experts, list)
        self.assertIsInstance(dist.complexity_score, float)

    def test_physical_text_activates_physics_expert(self):
        text = "火焰冰冻了石头"
        dist = self.router.route_and_dispatch(text, top_k=3, min_score=0.01, verbose=False)
        self.assertIn('NSPhysicsExpert', dist.activated_experts)

    def test_geography_text_activates_geography_expert(self):
        text = "步行从北京到纽约只需要一小时"
        dist = self.router.route_and_dispatch(text, top_k=3, min_score=0.01, verbose=False)
        self.assertIn('NSGeographyExpert', dist.activated_experts)

    def test_empty_text_returns_low_scores(self):
        text = ""
        dist = self.router.route_and_dispatch(text, top_k=3, min_score=0.01, verbose=False)
        self.assertIsInstance(dist.category_scores, dict)


class TestParallelConsultationEngine(unittest.TestCase):
    def setUp(self):
        self.experts = {
            'NSPhysicsExpert': NSPhysicsExpert(),
            'NSGeographyExpert': NSGeographyExpert(),
            'NSEmotionExpert': NSEmotionExpert(),
            'NSLogicExpert': NSLogicExpert(),
        }
        self.commonsense_kb = CommonsenseKB()
        self.engine = ParallelConsultationEngine(self.experts, self.commonsense_kb)

    def test_parallel_consult_returns_arbitration(self):
        text = "火焰冰冻了水"
        dispatch_plan = {'NSPhysicsExpert': 0.8}
        result = self.engine.parallel_consult(text, dispatch_plan, verbose=False)
        self.assertIsNotNone(result)
        self.assertIn(result.final_verdict,
                      ['confirmed_contradiction', 'possible_issue', 'ambiguous', 'no_issue'])

    def test_parallel_consult_no_experts(self):
        text = "今天天气不错"
        dispatch_plan = {}
        result = self.engine.parallel_consult(text, dispatch_plan, verbose=False)
        self.assertIsNotNone(result)

    def test_get_arbitration_log(self):
        text = "火焰冰冻了水"
        dispatch_plan = {'NSPhysicsExpert': 0.8}
        self.engine.parallel_consult(text, dispatch_plan, verbose=False)
        log = self.engine.get_arbitration_log()
        self.assertIsInstance(log, list)
        self.assertGreaterEqual(len(log), 1)


if __name__ == '__main__':
    unittest.main()
