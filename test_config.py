"""
test_config.py - Unit tests for configuration module.
"""
import unittest
import copy
import tempfile
import os

from prometheus_guard.config import load_config, validate_config, _deep_update
from prometheus_guard.exceptions import ConfigurationError


class TestLoadConfig(unittest.TestCase):
    def test_default_config(self):
        config = load_config(config_path="/nonexistent")
        self.assertIn('routing', config)
        self.assertIn('adversarial', config)
        self.assertIn('discriminator', config)
        self.assertIn('intuition', config)
        self.assertIn('memory', config)
        self.assertIn('certainty', config)
        self.assertIn('encoder', config)

    def test_default_values(self):
        from prometheus_guard.config import _DEFAULT_CONFIG
        self.assertEqual(_DEFAULT_CONFIG['routing']['complexity_threshold'], 0.3)
        self.assertEqual(_DEFAULT_CONFIG['routing']['top_k_experts'], 3)
        self.assertEqual(_DEFAULT_CONFIG['adversarial']['score_threshold'], 0.5)
        self.assertEqual(_DEFAULT_CONFIG['intuition']['threshold'], 0.85)

    def test_actual_config_loads(self):
        config = load_config()
        self.assertIn('routing', config)
        self.assertIn('experience_memory', config)

    def test_custom_config(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("routing:\n  complexity_threshold: 0.5\n")
            f.flush()
            config = load_config(f.name)
        os.unlink(f.name)
        self.assertEqual(config['routing']['complexity_threshold'], 0.5)

    def test_invalid_yaml(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: yaml: content: [")
            f.flush()
            config = load_config(f.name)
        os.unlink(f.name)
        self.assertIn('routing', config)

    def test_deep_update(self):
        base = {'a': {'b': 1, 'c': 2}, 'd': 3}
        override = {'a': {'b': 10}, 'e': 5}
        _deep_update(base, override)
        self.assertEqual(base['a']['b'], 10)
        self.assertEqual(base['a']['c'], 2)
        self.assertEqual(base['d'], 3)
        self.assertEqual(base['e'], 5)


class TestValidateConfig(unittest.TestCase):
    def test_valid_config(self):
        from prometheus_guard.config import _DEFAULT_CONFIG
        config = copy.deepcopy(_DEFAULT_CONFIG)
        validate_config(config)

    def test_invalid_complexity_threshold(self):
        from prometheus_guard.config import _DEFAULT_CONFIG
        config = copy.deepcopy(_DEFAULT_CONFIG)
        config['routing']['complexity_threshold'] = 2.0
        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_invalid_top_k(self):
        from prometheus_guard.config import _DEFAULT_CONFIG
        config = copy.deepcopy(_DEFAULT_CONFIG)
        config['routing']['top_k_experts'] = 0
        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_invalid_score_threshold(self):
        from prometheus_guard.config import _DEFAULT_CONFIG
        config = copy.deepcopy(_DEFAULT_CONFIG)
        config['adversarial']['score_threshold'] = -0.5
        with self.assertRaises(ConfigurationError):
            validate_config(config)

    def test_invalid_intuition_threshold(self):
        from prometheus_guard.config import _DEFAULT_CONFIG
        config = copy.deepcopy(_DEFAULT_CONFIG)
        config['intuition']['threshold'] = 1.5
        with self.assertRaises(ConfigurationError):
            validate_config(config)


if __name__ == '__main__':
    unittest.main()
