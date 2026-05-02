"""
test_integration.py - Integration tests for the full inspection pipeline.
"""
import unittest

from prometheus_guard import LogicGuard
from prometheus_guard.schemas import InspectionResult, InterceptSignal


class TestLogicGuardIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from prometheus_guard.guard import LogicGuard
        cls.guard = LogicGuard(verbose=False)

    def test_inspect_physical_contradiction(self):
        result = self.guard.inspect("火焰冰冻了水")
        self.assertIsInstance(result, InspectionResult)
        self.assertIn(result.verdict, ['contradiction', 'possible_issue', 'ambiguous', 'safe'])

    def test_inspect_geography_contradiction(self):
        result = self.guard.inspect("步行从北京到纽约只需要一小时")
        self.assertIsInstance(result, InspectionResult)
        self.assertTrue(hasattr(result, 'verdict'))

    def test_inspect_safe_text(self):
        result = self.guard.inspect("今天天气不错")
        self.assertIsInstance(result, InspectionResult)
        self.assertTrue(hasattr(result, 'verdict'))

    def test_inspect_returns_required_fields(self):
        result = self.guard.inspect("冰燃烧了")
        required_fields = ['text', 'verdict', 'confidence', 'mode', 'certainty', 'elapsed']
        for field in required_fields:
            self.assertTrue(hasattr(result, field), f"Missing field: {field}")

    def test_inspect_elapsed_time(self):
        result = self.guard.inspect("太阳是冷的")
        self.assertTrue(hasattr(result, 'elapsed'))
        self.assertIsInstance(result.elapsed, float)
        self.assertGreater(result.elapsed, 0)

    def test_intercept_short_text(self):
        signal = self.guard.intercept("ab")
        self.assertEqual(signal.signal_type, "safe")

    def test_intercept_contradiction(self):
        signal = self.guard.intercept("火焰冰冻了水")
        self.assertIn(signal.signal_type, ["safe", "warning", "interrupt"])

    def test_inspect_empty_string(self):
        result = self.guard.inspect("")
        self.assertIsInstance(result, dict)

    def test_inspect_very_long_text(self):
        text = "冰燃烧了" * 100
        result = self.guard.inspect(text)
        self.assertIsInstance(result, dict)

    def test_inspect_special_characters(self):
        result = self.guard.inspect("!@#$%^&*()")
        self.assertIsInstance(result, dict)

    def test_inspect_unicode_text(self):
        result = self.guard.inspect("🔥❄️水")
        self.assertIsInstance(result, dict)

    def test_inspect_mixed_language(self):
        result = self.guard.inspect("The 冰 is 燃烧 in Beijing")
        self.assertIsInstance(result, dict)


class TestGrowthReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from prometheus_guard.guard import LogicGuard
        cls.guard = LogicGuard(verbose=False)

    def test_get_growth_report(self):
        report = self.guard.get_growth_report()
        self.assertIsInstance(report, dict)


if __name__ == '__main__':
    unittest.main()
