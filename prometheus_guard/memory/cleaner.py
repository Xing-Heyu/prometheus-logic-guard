"""
cleaner.py - Prometheus-1 LogicGuard
ExperienceCleaner: 经验条目的衰减、淘汰与去重维护。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from prometheus_guard.config import load_config
from prometheus_guard.logger import get_logger
from filelock import FileLock

_logger = None

def _get_logger():
    global _logger
    if _logger is None:
        _logger = get_logger("prometheus_guard.memory.cleaner")
    return _logger


class ExperienceCleaner:
    """经验清理器 - 权重衰减、低价值淘汰、重复移除、上限控制。"""

    STREAM_BATCH_SIZE = 1000

    def __init__(self, storage_dir: str = "data/experience",
                 decay_factor: Optional[float] = None,
                 min_weight: Optional[float] = None,
                 trigger_count: Optional[int] = None):
        self.storage_dir = Path(storage_dir)

        config = self._load_config_safe()
        em = config.get("experience_memory", {})

        self.decay_factor = (decay_factor if decay_factor is not None
                             else em.get("decay_factor", 0.995))
        self.min_weight = (min_weight if min_weight is not None
                           else em.get("min_weight", 0.1))
        self.trigger_count = (trigger_count if trigger_count is not None
                              else em.get("trigger_count", 1000))
        self.max_entries = em.get("max_entries", 100000)

        self.total_writes_since_last_clean = 0
        self._clean_lock = FileLock(str(self.storage_dir / "clean.lock"))

    def _load_config_safe(self) -> dict:
        try:
            return load_config()
        except Exception:
            return {}

    def check_and_clean(self):
        """由写入器调用，检查是否需要清理。"""
        self.total_writes_since_last_clean += 1
        if self.total_writes_since_last_clean >= self.trigger_count:
            self.clean()
            self.total_writes_since_last_clean = 0

    def clean(self) -> int:
        with self._clean_lock:
            all_files = sorted(self.storage_dir.glob("*.jsonl"))
            total_kept = 0

            for jsonl_file in all_files:
                entries = []
                seen_hashes: set = set()

                with open(jsonl_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        entry_hash = entry.get("statement_hash", "")
                        if entry_hash and entry_hash in seen_hashes:
                            continue
                        if entry_hash:
                            seen_hashes.add(entry_hash)

                        entry["weight"] = entry.get("weight", 1.0) * self.decay_factor

                        if (entry["weight"] < self.min_weight
                                and entry.get("retrieval_count", 0) == 0):
                            continue

                        entries.append(entry)

                with open(jsonl_file, 'w', encoding='utf-8') as f:
                    for entry in entries:
                        f.write(json.dumps(entry, ensure_ascii=False) + '\n')

                total_kept += len(entries)

            total_kept = self._enforce_capacity_streaming(total_kept)

            return total_kept

    def _enforce_capacity_streaming(self, current_total: int) -> int:
        """流式上限控制：仅在超出容量时执行淘汰，避免全量加载。"""
        if current_total <= self.max_entries:
            return current_total

        excess = current_total - self.max_entries
        _get_logger().info(
            "[Cleaner] Capacity exceeded: %d > %d, removing %d low-value entries",
            current_total, self.max_entries, excess
        )

        scored_entries = []
        all_files = sorted(self.storage_dir.glob("*.jsonl"))
        for jsonl_file in all_files:
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        score = entry.get("weight", 1.0) / (entry.get("retrieval_count", 0) + 1)
                        scored_entries.append((score, entry.get("id", ""), entry))
                    except json.JSONDecodeError:
                        continue

        scored_entries.sort(key=lambda x: x[0])
        remove_ids = {e[1] for e in scored_entries[:excess]}

        kept_count = 0
        for jsonl_file in all_files:
            file_entries = []
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                        if entry.get("id") not in remove_ids:
                            file_entries.append(entry)
                    except json.JSONDecodeError:
                        continue
            with open(jsonl_file, 'w', encoding='utf-8') as f:
                for entry in file_entries:
                    f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            kept_count += len(file_entries)

        return kept_count

    def get_stats(self) -> dict:
        """返回缓存统计信息。"""
        total = 0
        total_weight = 0.0
        total_retrievals = 0

        for jsonl_file in self.storage_dir.glob("*.jsonl"):
            try:
                with open(jsonl_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                            total += 1
                            total_weight += entry.get("weight", 0)
                            total_retrievals += entry.get("retrieval_count", 0)
                        except json.JSONDecodeError:
                            continue
            except OSError:
                continue

        return {
            "total_entries": total,
            "average_weight": round(total_weight / max(total, 1), 4),
            "total_retrievals": total_retrievals,
            "storage_dir": str(self.storage_dir)
        }
