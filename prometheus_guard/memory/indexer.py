"""
indexer.py - Prometheus-1 LogicGuard
ExperienceIndexer: 语义索引与倒排索引的构建与维护。
支持 JSON 快照快速加载 + numpy 语义索引 + JSON 倒排索引。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from prometheus_guard.config import load_config
from prometheus_guard.encoder import get_global_encoder
from prometheus_guard.logger import get_logger
from filelock import FileLock

logger = get_logger("prometheus_guard.memory.indexer")


class ExperienceIndexer:
    """经验索引器 - 管理语义索引(numpy矩阵)和倒排索引(JSON对象)。"""

    def __init__(self, storage_dir: str = "data/experience",
                 max_entries: Optional[int] = None):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries or self._get_adaptive_limit()
        self.semantic_index: Optional[np.ndarray] = None
        self.id_map: dict = {}
        self.inverted_index: dict = {"entities": {}, "domain": {},
                                      "contradiction_type": {}}
        self.encoder = get_global_encoder()
        self._all_entries_cache: list = []
        self._index_lock = FileLock(str(self.storage_dir / "index.lock"))
        self._dirty = False
        self._save_counter = 0
        self._SAVE_INTERVAL = 10
        self._cleanup_tmp_files()

    def _cleanup_tmp_files(self):
        for tmp_file in self.storage_dir.glob("*.npy.tmp"):
            try:
                tmp_file.unlink()
            except OSError as e:
                logger.debug("[Indexer] Failed to cleanup tmp file %s: %s", tmp_file, e)
        for tmp_file in self.storage_dir.glob("*.json.tmp"):
            try:
                tmp_file.unlink()
            except OSError as e:
                logger.debug("[Indexer] Failed to cleanup tmp file %s: %s", tmp_file, e)

    def _get_adaptive_limit(self) -> int:
        """从 config.yaml 读取，若无配置则默认中型规模 100000。"""
        try:
            config = load_config()
            return config.get("experience_memory", {}).get("max_entries", 100000)
        except Exception:
            return 100000

    def _try_load_from_snapshot(self) -> Optional[list]:
        """尝试从 JSON 快照快速加载所有条目。"""
        snapshot_path = self.storage_dir / "experience_snapshot.json"
        if not snapshot_path.exists():
            return None
        try:
            with open(snapshot_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) > 0:
                return data
        except (json.JSONDecodeError, ValueError, OSError) as e:
            logger.warning("[Indexer] Failed to load snapshot from %s: %s", snapshot_path, e)
        return None

    def rebuild_on_startup(self):
        """系统启动时重建全部索引。优先使用 JSON 快照，其次 JSONL 文件。"""
        all_entries = self._try_load_from_snapshot()
        if all_entries is None:
            all_entries = self._load_all_entries_from_jsonl()

        self._all_entries_cache = all_entries

        if len(all_entries) > self.max_entries:
            all_entries = all_entries[-self.max_entries:]

        statements = [e.get("statement_summary", "") for e in all_entries]
        if statements:
            embeddings = self._encode_batch(statements)
            self.semantic_index = np.array(embeddings)
        else:
            self.semantic_index = np.empty((0, 384))

        self.id_map = {i: e["id"] for i, e in enumerate(all_entries)}

        self.inverted_index = {"entities": {}, "domain": {},
                                "contradiction_type": {}}
        for e in all_entries:
            self._add_to_inverted_index(e)

        self._save_index_files()

    def add_to_index(self, entry: dict) -> int:
        """新经验写入后增量更新索引，返回新条目的行号。"""
        embedding = np.array(self.encoder.encode(entry.get("statement_summary", "")))

        if self.semantic_index is None or self.semantic_index.size == 0:
            self.semantic_index = np.array([embedding])
        else:
            self.semantic_index = np.vstack([self.semantic_index, embedding])

        new_row = self.semantic_index.shape[0] - 1
        self.id_map[new_row] = entry["id"]

        self._add_to_inverted_index(entry)

        self._dirty = True
        self._save_counter += 1
        self._maybe_save()
        return new_row

    def _maybe_save(self):
        if self._dirty and self._save_counter >= self._SAVE_INTERVAL:
            self._save_index_files()
            self._dirty = False
            self._save_counter = 0

    def verify_integrity(self) -> dict:
        """验证索引文件的完整性，返回状态报告。发现问题时自动触发重建。"""
        report = {
            "semantic_index_valid": False,
            "id_map_valid": False,
            "inverted_index_valid": False,
            "consistency": False,
            "total_entries": 0,
            "issues": [],
            "auto_recovered": False,
        }

        index_path = self.storage_dir / "semantic_index.npy"
        if index_path.exists():
            try:
                loaded = np.load(str(index_path))
                if loaded.ndim == 2 and loaded.shape[1] == 384:
                    report["semantic_index_valid"] = True
                else:
                    report["issues"].append(f"semantic_index shape mismatch: {loaded.shape}")
            except Exception as e:
                report["issues"].append(f"semantic_index corrupt: {e}")

        idmap_path = self.storage_dir / "semantic_id_map.json"
        if idmap_path.exists():
            try:
                with open(idmap_path, 'r', encoding='utf-8') as f:
                    raw = json.load(f)
                if isinstance(raw, dict) and len(raw) > 0:
                    report["id_map_valid"] = True
            except Exception as e:
                report["issues"].append(f"id_map corrupt: {e}")

        inv_path = self.storage_dir / "inverted_index.json"
        if inv_path.exists():
            try:
                with open(inv_path, 'r', encoding='utf-8') as f:
                    raw = json.load(f)
                if isinstance(raw, dict):
                    report["inverted_index_valid"] = True
            except Exception as e:
                report["issues"].append(f"inverted_index corrupt: {e}")

        if self.semantic_index is not None and self.id_map:
            if self.semantic_index.shape[0] == len(self.id_map):
                report["consistency"] = True
            else:
                report["issues"].append(
                    f"mismatch: semantic_index rows={self.semantic_index.shape[0]}, id_map={len(self.id_map)}"
                )

        if not self._verify_index_integrity():
            report["issues"].append("checksum verification failed")

        report["total_entries"] = len(self.id_map)

        has_issues = bool(report["issues"])
        if has_issues:
            logger.warning("[INDEXER] Integrity issues detected: %s, auto-rebuilding...",
                           "; ".join(report["issues"][:3]))
            try:
                self.rebuild_on_startup()
                report["auto_recovered"] = True
                report["issues"].append("auto-recovery: index rebuilt from source data")
            except Exception as e:
                logger.error("[INDEXER] Auto-recovery failed: %s", e)
                report["issues"].append(f"auto-recovery failed: {e}")

        return report

    def _add_to_inverted_index(self, entry: dict):
        """将一条经验的实体、领域、矛盾类型加入倒排索引。"""
        for entity in entry.get("entities", []):
            inverted_entity = self.inverted_index["entities"]
            if entity not in inverted_entity:
                inverted_entity[entity] = []
            inverted_entity[entity].append(entry["id"])

        domain = entry.get("domain", "general")
        inverted_domain = self.inverted_index["domain"]
        if domain not in inverted_domain:
            inverted_domain[domain] = []
        inverted_domain[domain].append(entry["id"])

        ctype = entry.get("contradiction_type", "未分类")
        inverted_type = self.inverted_index["contradiction_type"]
        if ctype not in inverted_type:
            inverted_type[ctype] = []
        inverted_type[ctype].append(entry["id"])

    def _load_all_entries_from_jsonl(self) -> list:
        """加载 data/experience/ 下所有 JSONL 文件，按时间排序。"""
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
        return sorted(entries, key=lambda x: x.get("timestamp", ""))

    def _encode_batch(self, texts: list) -> list:
        """批量编码多个文本为384维向量。"""
        embeddings = []
        for text in texts:
            embeddings.append(self.encoder.encode(text))
        return embeddings

    _CHECKSUM_KEY = "__checksum__"

    def _compute_data_checksum(self) -> str:
        raw = json.dumps({
            "id_map": {str(k): v for k, v in sorted(self.id_map.items())},
            "inverted_keys": sorted(self.inverted_index.get("entities", {}).keys()),
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def _verify_index_integrity(self) -> bool:
        checksum_path = self.storage_dir / "index_checksum.json"
        if not checksum_path.exists():
            return True
        try:
            with open(checksum_path, 'r', encoding='utf-8') as f:
                stored = json.load(f)
            current = self._compute_data_checksum()
            return stored.get(self._CHECKSUM_KEY) == current
        except Exception:
            return True

    def _save_checksum(self):
        checksum_path = self.storage_dir / "index_checksum.json"
        data = {self._CHECKSUM_KEY: self._compute_data_checksum()}
        try:
            with open(checksum_path, 'w', encoding='utf-8') as f:
                json.dump(data, f)
        except OSError as e:
            logger.warning("[Indexer] Failed to save checksum to %s: %s", checksum_path, e)

    def _save_index_files(self):
        with self._index_lock:
            if self.semantic_index is not None:
                tmp_path = str(self.storage_dir / "semantic_index.npy.tmp")
                final_path = str(self.storage_dir / "semantic_index.npy")
                np.save(tmp_path, self.semantic_index)
                try:
                    os.replace(tmp_path, final_path)
                except OSError:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    np.save(final_path, self.semantic_index)

            idmap_tmp = self.storage_dir / "semantic_id_map.json.tmp"
            idmap_final = self.storage_dir / "semantic_id_map.json"
            with open(idmap_tmp, 'w', encoding='utf-8') as f:
                json.dump({str(k): v for k, v in self.id_map.items()}, f,
                          ensure_ascii=False, indent=2)
            try:
                idmap_tmp.replace(idmap_final)
            except OSError as e:
                logger.warning("[Indexer] Failed to replace id_map file: %s", e)

            inv_tmp = self.storage_dir / "inverted_index.json.tmp"
            inv_final = self.storage_dir / "inverted_index.json"
            with open(inv_tmp, 'w', encoding='utf-8') as f:
                json.dump(self.inverted_index, f, ensure_ascii=False, indent=2)
            try:
                inv_tmp.replace(inv_final)
            except OSError as e:
                logger.warning("[Indexer] Failed to replace inverted_index file: %s", e)

            self._save_checksum()

    def load_index_files(self) -> bool:
        """从磁盘加载已保存的索引文件，返回是否加载成功。"""
        index_path = self.storage_dir / "semantic_index.npy"
        idmap_path = self.storage_dir / "semantic_id_map.json"
        inv_path = self.storage_dir / "inverted_index.json"

        if not index_path.exists():
            return False

        try:
            self.semantic_index = np.load(str(index_path))
            with open(idmap_path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
                self.id_map = {int(k): v for k, v in raw.items()}
            with open(inv_path, 'r', encoding='utf-8') as f:
                self.inverted_index = json.load(f)
            return True
        except (OSError, json.JSONDecodeError, ValueError):
            return False
