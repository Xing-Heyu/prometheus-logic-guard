"""
test_logger.py - Unit tests for logging module.
"""
import unittest
import logging
import tempfile
import os

from prometheus_guard.logger import get_logger, configure_logging


class TestGetLogger(unittest.TestCase):
    def test_returns_logger(self):
        log = get_logger("test.module")
        self.assertIsInstance(log, logging.Logger)

    def test_same_name_returns_same_logger(self):
        log1 = get_logger("test.same")
        log2 = get_logger("test.same")
        self.assertEqual(log1.name, log2.name)

    def test_custom_level(self):
        log = get_logger("test.level", level=logging.DEBUG)
        self.assertEqual(log.level, logging.DEBUG)


class TestConfigureLogging(unittest.TestCase):
    def test_verbose_mode(self):
        configure_logging(verbose=True)
        root = logging.getLogger("prometheus_guard")
        self.assertEqual(root.level, logging.DEBUG)

    def test_file_output(self):
        import logging
        with tempfile.NamedTemporaryFile(suffix='.log', delete=False, mode='w') as f:
            log_path = f.name
        try:
            configure_logging(level=logging.DEBUG, log_file=log_path, verbose=False)
            root = logging.getLogger("prometheus_guard")
            test_log = logging.getLogger("prometheus_guard.test_file_output")
            test_log.info("test_message_for_file")
            for handler in root.handlers:
                handler.flush()
            with open(log_path, 'r', encoding='utf-8') as f:
                content = f.read()
            self.assertIn("test_message_for_file", content)
        finally:
            for handler in root.handlers[:]:
                if hasattr(handler, 'close'):
                    handler.close()
                root.removeHandler(handler)
            try:
                os.unlink(log_path)
            except PermissionError:
                pass

    def test_default_level(self):
        configure_logging(level=logging.WARNING, verbose=False)
        root = logging.getLogger("prometheus_guard")
        self.assertEqual(root.level, logging.WARNING)


if __name__ == '__main__':
    unittest.main()
