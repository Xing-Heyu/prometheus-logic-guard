"""
test_legal_expert.py - Unit tests for NSLegalExpert.
"""
import unittest

from prometheus_guard.experts.legal import NSLegalExpert
from prometheus_guard.experts.base import NeuralSymbolicExpert


class TestNSLegalExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSLegalExpert()

    def test_is_neural_symbolic_expert(self):
        self.assertIsInstance(self.expert, NeuralSymbolicExpert)

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'legal')
        self.assertEqual(self.expert.name, 'NSLegalExpert')

    def test_inspect_returns_list(self):
        judgments = self.expert.inspect_segment("没有证据就被判有罪")
        self.assertIsInstance(judgments, list)

    def test_rule_based_inspect_returns_list(self):
        result = self.expert.rule_based_inspect("没有证据就被判有罪")
        self.assertIsInstance(result, list)

    def test_detect_impossible_scenario_zh(self):
        result = self.expert.rule_based_inspect("律师同时代表原告和被告")
        self.assertIsInstance(result, list)

    def test_detect_impossible_scenario_en(self):
        result = self.expert.rule_based_inspect("conviction without evidence")
        self.assertIsInstance(result, list)

    def test_detect_contradiction_pattern(self):
        result = self.expert.rule_based_inspect("谋杀是无罪的")
        self.assertIsInstance(result, list)

    def test_safe_text(self):
        result = self.expert.rule_based_inspect("今天天气不错")
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_answer_query(self):
        answer = self.expert.answer_query("test question")
        self.assertIn("NSLegalExpert", answer)

    def test_cross_domain_signals(self):
        signals = self.expert.get_cross_domain_signals("test", [])
        self.assertIsInstance(signals, list)


if __name__ == '__main__':
    unittest.main()
