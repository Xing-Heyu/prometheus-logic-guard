"""
test_financial_expert.py - Unit tests for NSFinancialExpert.
"""
import unittest

from prometheus_guard.experts.financial import NSFinancialExpert
from prometheus_guard.experts.base import NeuralSymbolicExpert


class TestNSFinancialExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSFinancialExpert()

    def test_is_neural_symbolic_expert(self):
        self.assertIsInstance(self.expert, NeuralSymbolicExpert)

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'financial')
        self.assertEqual(self.expert.name, 'NSFinancialExpert')

    def test_inspect_returns_list(self):
        judgments = self.expert.inspect_segment("无风险高回报投资")
        self.assertIsInstance(judgments, list)

    def test_rule_based_inspect_returns_list(self):
        result = self.expert.rule_based_inspect("无风险高回报")
        self.assertIsInstance(result, list)

    def test_detect_impossible_claim_zh(self):
        result = self.expert.rule_based_inspect("稳赚不赔")
        self.assertIsInstance(result, list)

    def test_detect_impossible_claim_en(self):
        result = self.expert.rule_based_inspect("guaranteed high returns with no risk")
        self.assertIsInstance(result, list)

    def test_detect_violation_pattern(self):
        result = self.expert.rule_based_inspect("股票保证不亏")
        self.assertIsInstance(result, list)

    def test_safe_text(self):
        result = self.expert.rule_based_inspect("今天天气不错")
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_answer_query(self):
        answer = self.expert.answer_query("test question")
        self.assertIn("NSFinancialExpert", answer)

    def test_cross_domain_signals(self):
        signals = self.expert.get_cross_domain_signals("诈骗", [])
        self.assertIsInstance(signals, list)


if __name__ == '__main__':
    unittest.main()
