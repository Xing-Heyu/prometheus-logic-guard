"""
test_encoder.py - Unit tests for SemanticEncoder and Discriminator.
"""
import unittest

from prometheus_guard.encoder import SemanticEncoder, Discriminator, _get_st_model


class TestSemanticEncoder(unittest.TestCase):
    def setUp(self):
        self.encoder = SemanticEncoder()

    def test_init(self):
        self.assertIsNotNone(self.encoder)
        self.assertIsInstance(self.encoder.impossible_concepts, dict)

    def test_impossible_concepts_has_domains(self):
        domains = list(self.encoder.impossible_concepts.keys())
        self.assertIn('physical', domains)
        self.assertIn('geography', domains)
        self.assertIn('logic', domains)
        self.assertIn('emotion', domains)

    def test_impossible_concepts_nonempty(self):
        for domain, concepts in self.encoder.impossible_concepts.items():
            self.assertGreater(len(concepts), 0,
                               f"Domain {domain} has no impossible concepts")

    def test_boost_patterns_loaded(self):
        self.assertIsInstance(self.encoder._boost_patterns, dict)

    def test_keyword_boost_physical(self):
        result = self.encoder._keyword_boost_check("火焰冰冻了水", "physical")
        self.assertGreater(result['score'], 0.0)

    def test_keyword_boost_no_match(self):
        result = self.encoder._keyword_boost_check("今天天气不错", "physical")
        self.assertEqual(result['score'], 0.0)

    def test_check_semantic_conflict(self):
        is_conflict, score, concept = self.encoder.check_semantic_conflict(
            "冰燃烧了", "physical", threshold=0.3
        )
        self.assertIsInstance(is_conflict, bool)
        self.assertIsInstance(score, float)

    def test_check_semantic_conflict_with_contradiction(self):
        is_conflict, score, concept = self.encoder.check_semantic_conflict(
            "冰燃烧了", "physical", threshold=0.3
        )
        self.assertTrue(is_conflict)

    def test_encode_returns_vector(self):
        model = _get_st_model()
        if model is None:
            self.skipTest("sentence-transformers not available")
        vec = self.encoder.encode("test text")
        self.assertIsNotNone(vec)

    def test_similarity(self):
        model = _get_st_model()
        if model is None:
            self.skipTest("sentence-transformers not available")
        sim = self.encoder.similarity("冰燃烧了", "水着火燃烧")
        self.assertIsInstance(sim, float)
        self.assertGreater(sim, 0.0)


class TestDiscriminator(unittest.TestCase):
    def setUp(self):
        self.disc = Discriminator(reliability_threshold=0.5)

    def test_init(self):
        self.assertEqual(self.disc.threshold, 0.5)
        self.assertIn('rule_hit', self.disc.weights)

    def test_judge_rule_hit(self):
        features = {
            'rule_hit': True,
            'semantic_score': 0.5,
            'context_richness': 0.5,
            'cross_domain_signal': False,
            'confidence_calibration': 0.8,
        }
        result = self.disc.judge(features)
        self.assertIn('reliability', result)
        self.assertGreater(result['reliability'], 0.5)

    def test_judge_no_rule_hit(self):
        features = {
            'rule_hit': False,
            'semantic_score': 0.1,
            'context_richness': 0.3,
            'cross_domain_signal': False,
            'confidence_calibration': 0.5,
        }
        result = self.disc.judge(features)
        self.assertLess(result['reliability'], 0.5)

    def test_weights_sum_to_one(self):
        total = sum(self.disc.weights.values())
        self.assertAlmostEqual(total, 1.0, places=5)


if __name__ == '__main__':
    unittest.main()
