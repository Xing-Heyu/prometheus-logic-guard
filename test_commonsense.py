"""
test_commonsense.py - Unit tests for commonsense knowledge base.
"""
import unittest

from prometheus_guard.commonsense import CommonsenseKB, LocalCommonSenseKB, CommonSenseQuerier


class TestCommonsenseKB(unittest.TestCase):
    def setUp(self):
        self.kb = CommonsenseKB()

    def test_init(self):
        self.assertIsNotNone(self.kb)

    def test_query_returns_list(self):
        result = self.kb.query("水")
        self.assertIsInstance(result, list)

    def test_query_nonexistent(self):
        result = self.kb.query("不存在的东西xyz")
        self.assertIsInstance(result, list)


class TestLocalCommonSenseKB(unittest.TestCase):
    def setUp(self):
        self.kb = LocalCommonSenseKB()

    def test_init(self):
        self.assertIsNotNone(self.kb)

    def test_query(self):
        result = self.kb.query(head="水")
        self.assertIsInstance(result, list)

    def test_query_with_relation(self):
        result = self.kb.query(head="水", relation="IsA")
        self.assertIsInstance(result, list)

    def test_add_entry(self):
        self.kb.add_entry("测试实体", "IsA", "测试类别", weight=1.0)
        results = self.kb.query(head="测试实体")
        self.assertGreater(len(results), 0)


class TestCommonSenseQuerier(unittest.TestCase):
    def setUp(self):
        self.kb = LocalCommonSenseKB()
        self.querier = CommonSenseQuerier(self.kb)

    def test_query_commonsense(self):
        result = self.querier.query_commonsense("水", "IsA", "液体")
        self.assertIsInstance(result, dict)
        self.assertIn('violates_commonsense', result)
        self.assertIn('confidence', result)

    def test_query_commonsense_safe(self):
        result = self.querier.query_commonsense("水", "IsA", "液体")
        self.assertFalse(result['violates_commonsense'])

    def test_query_commonsense_violation(self):
        result = self.querier.query_commonsense("冰", "燃烧", "水")
        self.assertIsInstance(result, dict)


if __name__ == '__main__':
    unittest.main()
