"""
test_guard.py - Unit tests for LogicGuard entry point.
"""
import unittest

from prometheus_guard.schemas import InspectionResult, Contradiction, Correction, InterceptSignal
from prometheus_guard.signals import CertaintyLevel


class TestSchemas(unittest.TestCase):
    def test_inspection_result_creation(self):
        result = InspectionResult(
            text="test",
            verdict="safe",
            confidence=0.9,
            mode="deep_reasoning"
        )
        self.assertEqual(result.text, "test")
        self.assertEqual(result.verdict, "safe")

    def test_inspection_result_is_safe(self):
        result = InspectionResult(text="test", verdict="safe", confidence=0.9)
        self.assertTrue(result.is_safe)

    def test_inspection_result_has_contradiction(self):
        result = InspectionResult(text="test", verdict="contradiction", confidence=0.9)
        self.assertTrue(result.has_contradiction)

    def test_inspection_result_summary(self):
        result = InspectionResult(
            text="太阳从西边升起",
            verdict="contradiction",
            confidence=0.9,
            mode="deep_reasoning",
            contradictions=[
                Contradiction(
                    description="太阳从西方升起违反天文学常识",
                    domain="physical",
                    confidence=0.9,
                    expert="NSPhysicsExpert",
                    evidence=["太阳从东方升起"]
                )
            ]
        )
        summary = result.summary()
        self.assertIn("Verdict: contradiction", summary)
        self.assertIn("NSPhysicsExpert", summary)

    def test_contradiction_creation(self):
        c = Contradiction(
            description="test contradiction",
            domain="physical",
            confidence=0.8,
            expert="NSPhysicsExpert",
            evidence=["test"]
        )
        self.assertEqual(c.domain, "physical")

    def test_correction_creation(self):
        c = Correction(
            original="original text",
            corrected="corrected text",
            score=0.9,
            method="deep_reasoning"
        )
        self.assertEqual(c.original, "original text")
        self.assertEqual(c.corrected, "corrected text")

    def test_intercept_signal_safe(self):
        s = InterceptSignal(
            signal_type="safe",
            confidence=0.9,
            message="No issues"
        )
        self.assertEqual(s.signal_type, "safe")

    def test_intercept_signal_interrupt(self):
        s = InterceptSignal(
            signal_type="interrupt",
            confidence=0.95,
            message="Contradiction detected",
            suggested_fix="corrected text"
        )
        self.assertEqual(s.signal_type, "interrupt")
        self.assertEqual(s.suggested_fix, "corrected text")


class TestCertaintyLevel(unittest.TestCase):
    def test_values(self):
        self.assertEqual(CertaintyLevel.VERIFIED.value, "Verified")
        self.assertEqual(CertaintyLevel.SPECULATIVE.value, "Speculative")
        self.assertEqual(CertaintyLevel.UNKNOWN.value, "Unknown")


class TestGuardVerdictTranslation(unittest.TestCase):
    def test_verdict_mapping(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard.__new__(LogicGuard)
        guard.verbose = False

        self.assertEqual(guard._translate_verdict('confirmed_contradiction'), 'contradiction')
        self.assertEqual(guard._translate_verdict('possible_issue'), 'possible_issue')
        self.assertEqual(guard._translate_verdict('ambiguous'), 'ambiguous')
        self.assertEqual(guard._translate_verdict('no_issue'), 'safe')
        self.assertEqual(guard._translate_verdict('safe'), 'safe')
        self.assertEqual(guard._translate_verdict('unknown_verdict'), 'unknown_verdict')


class TestGuardInit(unittest.TestCase):
    """Tests that verify LogicGuard initialization works properly."""

    def test_instantiation(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard(verbose=False)
        self.assertIsNotNone(guard)
        self.assertIsNotNone(guard.encoder)
        self.assertIsNotNone(guard.meta_router)
        self.assertIsNotNone(guard.commonsense_kb)
        self.assertIsNotNone(guard.experts)
        self.assertIn('NSPhysicsExpert', guard.experts)
        self.assertIn('NSGeographyExpert', guard.experts)
        self.assertIn('NSEmotionExpert', guard.experts)
        self.assertIn('NSLogicExpert', guard.experts)

    def test_instantiation_with_config(self):
        from prometheus_guard.guard import LogicGuard
        import os
        config_path = os.path.join(os.path.dirname(__file__),
                                   'prometheus_guard', 'config.yaml')
        guard = LogicGuard(config_path=config_path, verbose=False)
        self.assertIsNotNone(guard)

    def test_instance_id_unique(self):
        from prometheus_guard.guard import LogicGuard
        guard1 = LogicGuard(verbose=False)
        guard2 = LogicGuard(verbose=False)
        self.assertNotEqual(guard1.instance_id, guard2.instance_id)


class TestGuardIntercept(unittest.TestCase):
    """Tests the intercept (streaming) method."""

    def test_intercept_short_text(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard(verbose=False)
        signal = guard.intercept("ab", "")
        self.assertEqual(signal.signal_type, "safe")
        self.assertIn("too short", signal.message.lower())

    def test_intercept_safe_text(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard(verbose=False)
        signal = guard.intercept("你好世界", "")
        self.assertIn(signal.signal_type, ("safe", "warning", "interrupt"))


class TestGuardGrowthReport(unittest.TestCase):
    def test_growth_report(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard(verbose=False)
        report = guard.get_growth_report()
        self.assertIsInstance(report, dict)
        self.assertIn("total_experience", report)
        self.assertIn("capabilities", report)


class TestGuardMain(unittest.TestCase):
    """Tests the CLI main() function."""

    def test_main_importable(self):
        from prometheus_guard.guard import main
        self.assertTrue(callable(main))


if __name__ == '__main__':
    unittest.main()
