"""
test_memory.py - Unit tests for memory module.
"""
import unittest
import tempfile
import os
import time

from prometheus_guard.memory.core import (
    ExperienceEntry, ExperienceMemory, IntuitionChannel, SystemIdentity
)
from prometheus_guard.encoder import SemanticEncoder


def _make_entry(original="test", corrected="corrected", domain="physical"):
    return ExperienceEntry(
        experience_id=f"test_{time.time()}",
        timestamp=time.strftime('%Y-%m-%dT%H:%M:%S'),
        original_text=original,
        category_scores={domain: 0.8},
        activated_experts=["NSPhysicsExpert"],
        corrected_text=corrected,
        logic_fingerprint="fp_test",
        contradiction_type=domain,
        confidence=0.8,
        correction_score=0.7,
    )


class TestExperienceEntry(unittest.TestCase):
    def test_creation(self):
        entry = _make_entry()
        self.assertEqual(entry.original_text, "test")
        self.assertEqual(entry.corrected_text, "corrected")

    def test_to_dict(self):
        entry = _make_entry()
        d = entry.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d['original_text'], "test")


class TestExperienceMemory(unittest.TestCase):
    def setUp(self):
        self.encoder = SemanticEncoder()
        self.tmpdir = tempfile.mkdtemp()
        self.memory = ExperienceMemory(
            encoder=self.encoder,
            storage_path=os.path.join(self.tmpdir, "test_memory.json"),
            verbose=False
        )

    def test_store_and_retrieve(self):
        entry = _make_entry("冰燃烧了", "冰不能燃烧")
        self.memory.store(entry)
        results = self.memory.retrieve_similar("冰燃烧了", top_k=1)
        self.assertIsInstance(results, list)

    def test_store_batch(self):
        entries = [_make_entry(f"test_{i}", f"fix_{i}") for i in range(5)]
        self.memory.store_batch(entries)
        stats = self.memory.get_stats()
        self.assertGreaterEqual(stats['total'], 5)

    def test_get_stats(self):
        stats = self.memory.get_stats()
        self.assertIn('total', stats)

    def test_persistence(self):
        entry = _make_entry("persist test", "persist fix")
        self.memory.store(entry)
        self.memory._save()
        new_memory = ExperienceMemory(
            encoder=self.encoder,
            storage_path=os.path.join(self.tmpdir, "test_memory.json"),
            verbose=False
        )
        new_memory._load()
        stats = new_memory.get_stats()
        self.assertGreaterEqual(stats['total'], 1)


class TestIntuitionChannel(unittest.TestCase):
    def setUp(self):
        self.encoder = SemanticEncoder()
        self.tmpdir = tempfile.mkdtemp()
        self.memory = ExperienceMemory(
            encoder=self.encoder,
            storage_path=os.path.join(self.tmpdir, "intuition_test.json"),
            verbose=False
        )
        self.channel = IntuitionChannel(self.memory, self.encoder)

    def test_no_similar_experience(self):
        result = self.channel.check_intuition("完全新的文本")
        self.assertIsNotNone(result)

    def test_with_similar_experience(self):
        entry = _make_entry("冰燃烧了", "冰不能燃烧")
        self.memory.store(entry)
        result = self.channel.check_intuition("冰燃烧了")
        self.assertIsNotNone(result)


class TestSystemIdentity(unittest.TestCase):
    def test_creation(self):
        identity = SystemIdentity(version="1.0.0")
        self.assertIsNotNone(identity)


if __name__ == '__main__':
    unittest.main()
