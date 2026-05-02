"""
test_exceptions.py - Unit tests for custom exception hierarchy.
"""
import unittest

from prometheus_guard.exceptions import (
    PrometheusGuardError, ConfigurationError, EncoderError,
    ExperienceMemoryError, MemoryWriteError, MemoryReadError,
    RouterError, ExpertError, AdversarialError,
    CertaintyError, InspectionError,
)


class TestExceptionHierarchy(unittest.TestCase):
    def test_base_exception(self):
        with self.assertRaises(PrometheusGuardError):
            raise PrometheusGuardError("test")

    def test_configuration_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise ConfigurationError("bad config")

    def test_encoder_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise EncoderError("encode failed")

    def test_memory_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise ExperienceMemoryError("memory error")

    def test_memory_write_error(self):
        with self.assertRaises(ExperienceMemoryError):
            raise MemoryWriteError("write failed")

    def test_memory_read_error(self):
        with self.assertRaises(ExperienceMemoryError):
            raise MemoryReadError("read failed")

    def test_router_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise RouterError("route failed")

    def test_expert_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise ExpertError("expert failed")

    def test_adversarial_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise AdversarialError("adversarial failed")

    def test_certainty_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise CertaintyError("certainty failed")

    def test_inspection_error(self):
        with self.assertRaises(PrometheusGuardError):
            raise InspectionError("inspection failed")

    def test_error_message(self):
        try:
            raise ConfigurationError("test message")
        except ConfigurationError as e:
            self.assertIn("test message", str(e))


class TestExceptionInheritance(unittest.TestCase):
    def test_all_inherit_from_base(self):
        exceptions = [
            ConfigurationError, EncoderError, ExperienceMemoryError,
            RouterError, ExpertError, AdversarialError,
            CertaintyError, InspectionError,
        ]
        for exc_class in exceptions:
            self.assertTrue(issubclass(exc_class, PrometheusGuardError))

    def test_memory_subtypes(self):
        self.assertTrue(issubclass(MemoryWriteError, ExperienceMemoryError))
        self.assertTrue(issubclass(MemoryReadError, ExperienceMemoryError))


if __name__ == '__main__':
    unittest.main()
