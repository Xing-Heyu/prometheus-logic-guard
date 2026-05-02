"""
test_signals.py - Unit tests for signal types and engine infrastructure.
"""
import unittest

from prometheus_guard.signals import (
    SignalType, CertaintyLevel, EngineSignal, SignalQueue,
    MainEngine, SubEngine, DualEngineSystem
)


class TestSignalType(unittest.TestCase):
    def test_values(self):
        self.assertEqual(SignalType.WARNING.value, "WARNING")
        self.assertEqual(SignalType.INTERRUPT.value, "INTERRUPT")
        self.assertEqual(SignalType.FEEDBACK.value, "FEEDBACK")

    def test_all_types(self):
        types = list(SignalType)
        self.assertGreaterEqual(len(types), 3)


class TestCertaintyLevel(unittest.TestCase):
    def test_values(self):
        self.assertEqual(CertaintyLevel.VERIFIED.value, "Verified")
        self.assertEqual(CertaintyLevel.SPECULATIVE.value, "Speculative")
        self.assertEqual(CertaintyLevel.UNKNOWN.value, "Unknown")


class TestEngineSignal(unittest.TestCase):
    def test_creation(self):
        signal = EngineSignal(
            signal_type=SignalType.WARNING,
            source="test",
            target="main",
            content="test content",
        )
        self.assertEqual(signal.signal_type, SignalType.WARNING)
        self.assertEqual(signal.source, "test")


class TestSignalQueue(unittest.TestCase):
    def test_creation(self):
        queue = SignalQueue()
        self.assertIsNotNone(queue)

    def test_send_and_receive(self):
        queue = SignalQueue()
        signal = EngineSignal(
            signal_type=SignalType.WARNING,
            source="test",
            target="main",
            content="test"
        )
        queue.send(signal, block=True)
        result = queue.receive(block=True, timeout=1.0)
        self.assertIsNotNone(result)
        self.assertEqual(result.source, "test")


class TestMainEngine(unittest.TestCase):
    def test_init(self):
        queue = SignalQueue()
        engine = MainEngine(signal_queue=queue)
        self.assertIsNotNone(engine)


class TestSubEngine(unittest.TestCase):
    def test_init(self):
        queue = SignalQueue()
        engine = SubEngine(signal_queue=queue)
        self.assertIsNotNone(engine)


class TestDualEngineSystem(unittest.TestCase):
    def test_init(self):
        system = DualEngineSystem()
        self.assertIsNotNone(system)


if __name__ == '__main__':
    unittest.main()
