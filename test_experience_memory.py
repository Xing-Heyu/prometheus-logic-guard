"""
test_experience_memory.py - 经验记忆缓存模块端到端测试
验证 prometheus_guard/memory/ 下四个核心组件的全部验收标准。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from prometheus_guard.memory.writer import ExperienceWriter
from prometheus_guard.memory.indexer import ExperienceIndexer
from prometheus_guard.memory.retriever import ExperienceRetriever
from prometheus_guard.memory.cleaner import ExperienceCleaner


class TestExperienceMemory:
    """经验记忆缓存模块全量验收测试"""

    @classmethod
    def setup_class(cls):
        cls.tmpdir = tempfile.mkdtemp(prefix="em_test_")
        cls.storage = Path(cls.tmpdir) / "data" / "experience"
        cls.storage.mkdir(parents=True, exist_ok=True)

    @classmethod
    def teardown_class(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _make_inspection(self, certainty="Unknown", confidence=0.3,
                         ctype="物理矛盾", resolution="判别器判定为虚构",
                         domain="physical", contradictions=True,
                         correction=""):
        result = {
            "certainty": certainty,
            "contradiction_type": ctype,
            "domain": domain,
            "confidence_score": confidence,
            "resolution": resolution,
            "reflection_chain": [],
            "correction": correction,
        }
        if contradictions:
            result["contradictions"] = [{"描述": "测试矛盾"}]
        return result

    # ========== ExperienceWriter 测试 ==========

    def test_writer_should_write_unknown_fictional(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection(certainty="Unknown", resolution="判别器判定为虚构")
        assert w.should_write(insp) is True

    def test_writer_should_write_speculative_low_confidence(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection(certainty="Speculative", confidence=0.3)
        assert w.should_write(insp) is True

    def test_writer_should_write_verified_with_contradictions(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection(certainty="Verified", contradictions=True,
                                      resolution="")
        assert w.should_write(insp) is True

    def test_writer_should_not_write_speculative_high_confidence(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection(certainty="Speculative", confidence=0.8)
        assert w.should_write(insp) is False

    def test_writer_should_not_write_verified_clean(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection(certainty="Verified", contradictions=False,
                                      resolution="")
        assert w.should_write(insp) is False

    def test_writer_write_success(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection()
        exp_id, entry = w.write(insp, "火焰冻结河水", ["火", "冰", "河水"],
                                ["火焰-冻结-河水"])
        assert exp_id is not None
        assert entry is not None
        assert exp_id.startswith("exp_")
        assert entry["id"] == exp_id
        assert entry["statement_summary"] == "火焰冻结河水"
        assert entry["retrieval_count"] == 0
        assert entry["weight"] == 1.0

        week_files = list(self.storage.glob("*.jsonl"))
        assert len(week_files) >= 1

    def test_writer_dedup_same_hash(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection()
        eid1, e1 = w.write(insp, "测试去重语句", ["A"], ["R"])
        eid2, e2 = w.write(insp, "测试去重语句", ["A"], ["R"])
        assert eid1 is not None
        assert eid2 is None

    # ========== ExperienceIndexer 测试 ==========

    def test_indexer_rebuild_and_add(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection()
        eid1, e1 = w.write(insp, "火焰冻结河水-alpha", ["火", "冰", "河水"],
                           ["冻结"])

        idx = ExperienceIndexer(str(self.storage), max_entries=1000)
        idx.rebuild_on_startup()

        assert idx.semantic_index is not None
        assert idx.semantic_index.shape[0] >= 1
        assert idx.semantic_index.shape[1] == 384
        assert len(idx.id_map) >= 1
        assert "火" in idx.inverted_index.get("entities", {})

        eid2, e2 = w.write(insp, "闪电融化雪山-beta", ["闪电", "雪山"], ["融化"])
        row = idx.add_to_index(e2)
        assert row >= 0
        assert idx.semantic_index.shape[0] >= 2
        assert row in idx.id_map

        assert (self.storage / "semantic_index.npy").exists()
        assert (self.storage / "semantic_id_map.json").exists()
        assert (self.storage / "inverted_index.json").exists()

    def test_indexer_load_saved_files(self):
        idx1 = ExperienceIndexer(str(self.storage), max_entries=1000)
        idx1.rebuild_on_startup()

        idx2 = ExperienceIndexer(str(self.storage), max_entries=1000)
        loaded = idx2.load_index_files()
        if idx1.semantic_index is not None and idx1.semantic_index.size > 0:
            assert loaded is True
            assert idx2.semantic_index is not None
        else:
            assert True

    def test_indexer_max_entries_limit(self):
        idx = ExperienceIndexer(str(self.storage), max_entries=5)
        idx.rebuild_on_startup()
        assert idx.semantic_index is not None
        assert idx.semantic_index.shape[0] <= 5

    # ========== ExperienceRetriever 测试 ==========

    def test_retriever_returns_results(self):
        idx = ExperienceIndexer(str(self.storage), max_entries=1000)
        idx.rebuild_on_startup()

        retriever = ExperienceRetriever(idx)
        results = retriever.retrieve("火焰冰冻河水", ["火", "冰", "河水"],
                                      contradiction_type="物理矛盾", top_k=5)
        assert isinstance(results, list)
        assert len(results) <= 5
        for r in results:
            assert "id" in r
            assert "score" in r
            assert "sources" in r

    def test_retriever_empty_index_no_error(self):
        empty_dir = Path(self.tmpdir) / "empty_exp"
        empty_dir.mkdir(parents=True, exist_ok=True)
        w = ExperienceWriter(str(empty_dir))
        # 不写入任何数据
        idx = ExperienceIndexer(str(empty_dir), max_entries=1000)
        idx.rebuild_on_startup()

        retriever = ExperienceRetriever(idx)
        results = retriever.retrieve("测试查询", ["X"], top_k=5)
        assert results == []

    # ========== ExperienceCleaner 测试 ==========

    def test_cleaner_decay_and_stats(self):
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection(confidence=0.2)
        w.write(insp, "清理测试语句-cleaner", ["X"], ["Y"])

        cleaner = ExperienceCleaner(str(self.storage), trigger_count=1,
                                     decay_factor=0.5, min_weight=0.05)
        cleaner.total_writes_since_last_clean = 999
        cleaner.check_and_clean()

        stats = cleaner.get_stats()
        assert "total_entries" in stats
        assert "average_weight" in stats
        assert stats["storage_dir"] == str(self.storage)

        for jsonl_file in self.storage.glob("*.jsonl"):
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    if "清理测试语句-cleaner" in entry.get("statement_summary", ""):
                        assert entry["weight"] < 1.0

    # ========== 配置文件验证 ==========

    def test_config_yaml_has_experience_memory(self):
        import yaml
        config_path = Path(__file__).parent / "prometheus_guard" / "config.yaml"
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        assert "experience_memory" in config
        em = config["experience_memory"]
        assert "storage_dir" in em
        assert "max_entries" in em
        assert "decay_factor" in em
        assert "min_weight" in em
        assert "trigger_count" in em
        assert "top_k_retrieval" in em
        assert "semantic_threshold" in em
        assert "fusion_weights" in em

    # ========== 跨平台兼容性 ==========

    def test_pathlib_usage(self):
        w = ExperienceWriter(str(self.storage))
        assert isinstance(w.storage_dir, Path)

        week = w._get_week_file()
        assert isinstance(week, str)
        assert ".jsonl" in week

    # ========== 摘要存储验证 ==========

    def test_statement_summary_not_full_text(self):
        long_text = "这是一个非常长的测试文本" * 20
        w = ExperienceWriter(str(self.storage))
        insp = self._make_inspection()
        eid, entry = w.write(insp, long_text, ["测试"], ["验证"])
        if entry:
            assert len(entry["statement_summary"]) <= 100

    # ========== 集成验证 ==========

    def test_integration_guard_has_memory_modules(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard(verbose=False)
        assert hasattr(guard, 'em_indexer')
        assert hasattr(guard, 'em_writer')
        assert hasattr(guard, 'em_retriever')
        assert hasattr(guard, 'em_cleaner')

    def test_integration_growth_report(self):
        from prometheus_guard.guard import LogicGuard
        guard = LogicGuard(verbose=False)
        report = guard.get_growth_report()
        assert "experience_cache" in report
        assert "total_entries" in report["experience_cache"]


def run_all_tests():
    test = TestExperienceMemory()
    test.setup_class()

    passed = 0
    failed = 0
    failures = []

    test_methods = [m for m in dir(test) if m.startswith("test_")]
    for method_name in test_methods:
        method = getattr(test, method_name)
        try:
            method()
            passed += 1
            print(f"  [PASS] {method_name}")
        except Exception as e:
            failed += 1
            failures.append((method_name, str(e)))
            print(f"  [FAIL] {method_name}: {e}")

    test.teardown_class()

    print(f"\n{'='*60}")
    print(f"Results: {passed} passed, {failed} failed")
    if failures:
        for name, err in failures:
            print(f"  FAIL: {name} -> {err}")
    print(f"{'='*60}")

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
