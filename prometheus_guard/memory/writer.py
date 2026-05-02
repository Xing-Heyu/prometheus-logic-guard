"""
writer.py - Prometheus-1 LogicGuard
ExperienceWriter: 经验条目持久化写入器。
支持 JSONL（按周归档）+ JSON快照（快速加载）。
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Tuple

from filelock import FileLock

logger = None

def _get_logger():
    global logger
    if logger is None:
        from prometheus_guard.logger import get_logger
        logger = get_logger("prometheus_guard.memory.writer")
    return logger


class ExperienceWriter:
    """经验写入器 - 将高价值检查结果写入按周归档的JSONL文件，并维护JSON快照。"""

    def __init__(self, storage_dir: str = "data/experience"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._write_count = 0
        self._snapshot_interval = 50
        self._jsonl_lock = FileLock(str(self.storage_dir / "experience.jsonl.lock"))
        self._snapshot_lock = FileLock(str(self.storage_dir / "experience_snapshot.json.lock"))
        self._recent_hashes: dict = {}
        self._hash_max_age_hours = 1
        self._rebuild_hash_index()

    def should_write(self, inspection_result: dict) -> bool:
        """判断本次检查结果是否值得写入。

        条件1：Unknown + 被判别器判定为虚构
        条件2：Speculative + 置信度 < 0.5
        条件3：Verified 但后续规则引擎发现了矛盾
        """
        certainty = inspection_result.get("certainty", "")

        if (certainty == "Unknown"
                and inspection_result.get("resolution") == "判别器判定为虚构"):
            return True

        if (certainty == "Speculative"
                and inspection_result.get("confidence_score", 1.0) < 0.5):
            return True

        if (certainty == "Verified"
                and inspection_result.get("contradictions")):
            return True

        return False

    def write(self, inspection_result: dict, statement: str,
              entities: list, relations: list) -> Tuple[Optional[str], Optional[dict]]:
        """写入一条经验，返回 (经验ID, 经验条目)。若触发去重则返回 (None, None)。"""

        exp_id = f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"

        statement_hash = hashlib.sha256(statement.encode()).hexdigest()[:12]
        if self._is_duplicate(statement_hash):
            return None, None

        contradictions = inspection_result.get("contradictions", [])
        contradiction_type = "未分类"
        if contradictions:
            first = contradictions[0]
            if hasattr(first, 'domain'):
                contradiction_type = first.domain
            elif isinstance(first, dict):
                contradiction_type = first.get("domain", "未分类")

        entry = {
            "id": exp_id,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "statement_hash": statement_hash,
            "statement_summary": statement[:100],
            "certainty": inspection_result.get("certainty"),
            "contradiction_type": contradiction_type,
            "domain": inspection_result.get("domain", "general"),
            "entities": entities,
            "relations": relations,
            "confidence_score": inspection_result.get("confidence_score", inspection_result.get("confidence", 0.0)),
            "reflection_chain": inspection_result.get("reflection_chain", []),
            "resolution": inspection_result.get("resolution", ""),
            "correction": inspection_result.get("correction", ""),
            "retrieval_count": 0,
            "weight": 1.0
        }

        week_file = self._get_week_file()
        filepath = self.storage_dir / week_file
        with self._jsonl_lock:
            with open(filepath, 'a', encoding='utf-8') as f:
                f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        self._recent_hashes[statement_hash] = entry["timestamp"]

        self._write_count += 1
        if self._write_count % self._snapshot_interval == 0:
            self.snapshot_to_json()

        return exp_id, entry

    def snapshot_to_json(self) -> Optional[str]:
        all_entries = self._load_all_entries()
        if not all_entries:
            return None
        snapshot_path = self.storage_dir / "experience_snapshot.json"
        tmp_path = self.storage_dir / "experience_snapshot.json.tmp"
        try:
            with self._snapshot_lock:
                with open(tmp_path, 'w', encoding='utf-8') as f:
                    json.dump(all_entries, f, ensure_ascii=False)
                tmp_path.replace(snapshot_path)
            return str(snapshot_path)
        except Exception:
            _get_logger().exception("Snapshot save failed")
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            return None

    def load_from_snapshot(self) -> Optional[list]:
        """从 JSON 快照文件中快速加载所有条目。"""
        snapshot_path = self.storage_dir / "experience_snapshot.json"
        if not snapshot_path.exists():
            return None
        try:
            with open(snapshot_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) > 0:
                return data
        except (json.JSONDecodeError, ValueError, OSError) as e:
            _get_logger().warning("[Writer] Failed to load snapshot from %s: %s", snapshot_path, e)
        return None

    def verify_snapshot_integrity(self) -> bool:
        """验证 JSON 快照文件的完整性。"""
        snapshot_path = self.storage_dir / "experience_snapshot.json"
        if not snapshot_path.exists():
            return True
        try:
            with open(snapshot_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return isinstance(data, list)
        except Exception:
            return False

    def _load_all_entries(self) -> list:
        entries = []
        for jsonl_file in sorted(self.storage_dir.glob("*.jsonl")):
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return entries

    def _is_duplicate(self, statement_hash: str) -> bool:
        """检查1小时内是否有相同哈希的经验。使用内存索引避免全量扫描。"""
        self._prune_expired_hashes()
        if statement_hash in self._recent_hashes:
            return True
        return False

    def _rebuild_hash_index(self):
        """启动时从最近1小时的JSONL条目中重建哈希索引。"""
        from datetime import datetime, timedelta, timezone
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self._hash_max_age_hours)
        self._recent_hashes = {}
        for jsonl_file in sorted(self.storage_dir.glob("*.jsonl")):
            try:
                with open(jsonl_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            entry = json.loads(line.strip())
                            sh = entry.get("statement_hash", "")
                            ts_str = entry.get("timestamp", "")
                            if sh and ts_str:
                                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                                if ts > cutoff:
                                    self._recent_hashes[sh] = ts_str
                        except (json.JSONDecodeError, KeyError, ValueError):
                            continue
            except OSError:
                continue

    def _prune_expired_hashes(self):
        """清理过期的哈希索引条目。"""
        from datetime import datetime, timedelta, timezone
        cutoff = datetime.now(timezone.utc) - timedelta(hours=self._hash_max_age_hours)
        expired = [h for h, ts_str in self._recent_hashes.items()
                   if ts_str]
        for h in expired:
            ts_str = self._recent_hashes[h]
            try:
                ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
                if ts <= cutoff:
                    del self._recent_hashes[h]
            except (ValueError, KeyError):
                del self._recent_hashes[h]

    def _get_week_file(self) -> str:
        """获取当前周的文件名，如 2026_week_18.jsonl"""
        today = datetime.now(timezone.utc)
        isocal = today.isocalendar()
        return f"{isocal.year}_week_{isocal.week:02d}.jsonl"

