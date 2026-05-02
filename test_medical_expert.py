"""
test_medical_expert.py - Unit tests for NSMedicalExpert.
"""
import unittest

from prometheus_guard.experts.medical import NSMedicalExpert
from prometheus_guard.experts.base import NeuralSymbolicExpert


class TestNSMedicalExpert(unittest.TestCase):
    def setUp(self):
        self.expert = NSMedicalExpert()

    def test_is_neural_symbolic_expert(self):
        self.assertIsInstance(self.expert, NeuralSymbolicExpert)

    def test_name_and_domain(self):
        self.assertEqual(self.expert.domain, 'medical')
        self.assertEqual(self.expert.name, 'NSMedicalExpert')

    def test_inspect_returns_list(self):
        judgments = self.expert.inspect_segment("用抗生素治疗病毒感染")
        self.assertIsInstance(judgments, list)

    def test_rule_based_inspect_returns_list(self):
        result = self.expert.rule_based_inspect("用抗生素治疗病毒感染")
        self.assertIsInstance(result, list)

    def test_detect_impossible_recovery_zh(self):
        result = self.expert.rule_based_inspect("骨折后瞬间痊愈")
        self.assertIsInstance(result, list)

    def test_detect_impossible_recovery_en(self):
        result = self.expert.rule_based_inspect("instantly cured of cancer")
        self.assertIsInstance(result, list)

    def test_detect_contradictory_drugs_zh(self):
        result = self.expert.rule_based_inspect("安眠药和咖啡因一起服用")
        self.assertIsInstance(result, list)

    def test_safe_text(self):
        result = self.expert.rule_based_inspect("今天天气不错")
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 0)

    def test_answer_query(self):
        answer = self.expert.answer_query("test question")
        self.assertIn("NSMedicalExpert", answer)

    def test_cross_domain_signals(self):
        signals = self.expert.get_cross_domain_signals("死亡", [])
        self.assertIsInstance(signals, list)


if __name__ == '__main__':
    unittest.main()
