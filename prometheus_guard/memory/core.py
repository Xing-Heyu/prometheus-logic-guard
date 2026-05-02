"""
core.py - Prometheus LogicGuard
Memory core: ExperienceEntry, ExperienceMemory, IntuitionChannel, etc.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Set, Union, TYPE_CHECKING
import hashlib
import json
import logging
import os
import random
import threading
import time

import warnings
warnings.filterwarnings('ignore', category=UserWarning, module='jieba')
import jieba
jieba.setLogLevel(logging.ERROR)

from prometheus_guard.logger import get_logger
from prometheus_guard.schemas import BoundedList
from filelock import FileLock

logger = get_logger("prometheus_guard.memory")

INTUITION_THRESHOLD = 0.85
INTUITION_MIN_SIMILARITY = 0.5
EXPERIENCE_VALUE_CONF_WEIGHT = 0.4
EXPERIENCE_VALUE_SCORE_WEIGHT = 0.3
EXPERIENCE_VALUE_COMPLEXITY_WEIGHT = 0.3
TUNE_CHECK_INTERVAL = 10
MIN_EXPERIENCES_FOR_TUNE = 3
TUNE_BATCH_SIZE = 5
TUNE_CONFIDENCE_HIGH = 0.8
TUNE_THRESHOLD_MIN = 0.3
TUNE_THRESHOLD_MAX = 0.7
TUNE_DECREMENT = 0.02
TUNE_INCREMENT = 0.01
TUNE_MIN_VALUE = 0.3

if TYPE_CHECKING:
    from prometheus_guard.encoder import SemanticEncoder
    from prometheus_guard.router import MetaCognitiveRouter, TaskDistribution

@dataclass
class ExperienceEntry:

    """经验条目 -- 系统的情景记忆"""

    experience_id: str

    timestamp: str

    original_text: str

    category_scores: Dict[str, float]

    activated_experts: List[str]

    corrected_text: str

    logic_fingerprint: str

    contradiction_type: str

    confidence: float

    correction_score: float

    vector: Union[List[float], Dict[str, float]] = field(default_factory=list)

    access_count: int = 0

    value_score: float = 0.5



    def to_dict(self) -> dict:

        d = asdict(self)

        return d



    @classmethod

    def from_dict(cls, d: dict) -> 'ExperienceEntry':

        return cls(**d)







class ExperienceLogger:

    """

    经验提取器 -- 监听每一次成功的对抗仲裁或修正



    当一个 APPROVED 提案被采纳时，创建经验条目：

    1. 触发矛盾的原始文本段

    2. 元认知路由器当时输出的任务分布

    3. 最终被采用的修正片段

    4. 生效的逻辑指纹

    """



    def __init__(self, encoder: SemanticEncoder):
        self.encoder = encoder
        self._pending_experiences: List[ExperienceEntry] = []
        self._pending_lock = threading.Lock()



    def log_successful_correction(self,

                                   original_text: str,

                                   dispatch: TaskDistribution,

                                   corrected_text: str,

                                   fingerprint: str,

                                   contradiction_type: str,

                                   confidence: float,

                                   correction_score: float) -> ExperienceEntry:

        """记录一次成功的修正经验"""

        exp_id = self._generate_id(original_text, corrected_text)

        timestamp = datetime.now().isoformat()



        vector = self.encoder.encode_to_sparse(original_text)



        value = self._compute_value(confidence, correction_score, dispatch.complexity_score)



        entry = ExperienceEntry(

            experience_id=exp_id,

            timestamp=timestamp,

            original_text=original_text,

            category_scores=dispatch.category_scores,

            activated_experts=dispatch.activated_experts,

            corrected_text=corrected_text,

            logic_fingerprint=fingerprint,

            contradiction_type=contradiction_type,

            confidence=confidence,

            correction_score=correction_score,

            vector=vector,

            access_count=0,

            value_score=value

        )



        with self._pending_lock:
            self._pending_experiences.append(entry)
        return entry

    def drain_pending(self) -> List[ExperienceEntry]:
        """取出所有待存入的经验"""
        with self._pending_lock:
            experiences = self._pending_experiences.copy()
            self._pending_experiences.clear()
        return experiences



    def _generate_id(self, original: str, corrected: str) -> str:

        raw = f"{original}|{corrected}|{time.time()}"

        return hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]



    def _compute_value(self, confidence: float, score: float,

                        complexity: float) -> float:

        """计算经验价值分"""

        return min(confidence * EXPERIENCE_VALUE_CONF_WEIGHT + score * EXPERIENCE_VALUE_SCORE_WEIGHT + complexity * EXPERIENCE_VALUE_COMPLEXITY_WEIGHT, 1.0)







class ExperienceMemory:

    """

    情景记忆库 -- 基于向量相似度的本地记忆存储



    不依赖 ChromaDB 或 FAISS，使用 SemanticEncoder + 余弦相似度

    实现"笨拙但透明"的向量检索



    持久化到 JSON 文件，每次启动自动加载

    """



    def __init__(self, encoder: SemanticEncoder,
                 storage_path: str = None,
                 verbose: bool = False):
        self.encoder = encoder
        self.verbose = verbose

        self._entries: Dict[str, ExperienceEntry] = {}

        self._storage_path = storage_path or os.path.join(

            os.path.dirname(__file__), 'experience_memory.json'

        )

        self._load()

        self._lock = threading.RLock()
        self._filelock = FileLock(self._storage_path + ".lock")
        self._dirty = False
        self._save_counter = 0
        self._SAVE_INTERVAL = 10

    def store(self, entry: ExperienceEntry):
        """存入一条经验"""
        with self._lock:
            self._entries[entry.experience_id] = entry
            self._dirty = True
            self._save_counter += 1
            self._maybe_save()

    _FILELOCK_TIMEOUT = 5.0

    def _maybe_save(self):
        if self._dirty and self._save_counter >= self._SAVE_INTERVAL:
            if self._save():
                self._dirty = False
                self._save_counter = 0



    def store_batch(self, entries: List[ExperienceEntry]):

        """批量存入"""

        with self._lock:
            for entry in entries:

                self._entries[entry.experience_id] = entry

            self._save()



    def retrieve_similar(self, query_text: str,

                          top_k: int = 3,

                          min_similarity: float = 0.3) -> List[Tuple[ExperienceEntry, float]]:

        """

        检索相似经验



        :param query_text: 查询文本

        :param top_k: 返回最相似的k条

        :param min_similarity: 最低相似度阈值

        :return: [(ExperienceEntry, similarity_score)]

        """

        if not self._entries:

            return []



        query_vector = self.encoder.encode_to_sparse(query_text)

        scored = []
        with self._lock:
            for exp_id, entry in self._entries.items():
                if not entry.vector:
                    continue
                sim = self.encoder.cosine_similarity(query_vector, entry.vector)
                if sim >= min_similarity:
                    scored.append((entry, sim))



        scored.sort(key=lambda x: -x[1])



        results = []

        with self._lock:
            for entry, sim in scored[:top_k]:

                entry.access_count += 1

                results.append((entry, sim))


            if results:

                self._save()



        return results



    def sample_high_value(self, n: int = 5,

                           min_value: float = 0.3) -> List[ExperienceEntry]:

        """采样高价值经验（用于经验重放）"""

        candidates = [

            e for e in self._entries.values()

            if e.value_score >= min_value

        ]

        if not candidates:

            candidates = list(self._entries.values())

        if not candidates:

            return []

        n = min(n, len(candidates))

        return random.sample(candidates, n)



    def get_stats(self) -> Dict:

        """获取记忆库统计"""

        if not self._entries:

            return {'total': 0, 'avg_value': 0, 'total_accesses': 0}



        values = [e.value_score for e in self._entries.values()]

        accesses = [e.access_count for e in self._entries.values()]

        types = Counter(e.contradiction_type for e in self._entries.values())



        return {

            'total': len(self._entries),

            'avg_value': round(sum(values) / len(values), 3),

            'total_accesses': sum(accesses),

            'contradiction_types': dict(types),

            'top_accessed': sorted(

                self._entries.values(),

                key=lambda e: -e.access_count

            )[:3] if self._entries else []

        }



    def _save(self) -> bool:
        """持久化到JSON，返回是否成功"""
        with self._lock:
            data = {}
            for exp_id, entry in self._entries.items():
                data[exp_id] = entry.to_dict()
            try:
                with self._filelock.acquire(timeout=self._FILELOCK_TIMEOUT):
                    tmp_path = self._storage_path + ".tmp"
                    with open(tmp_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, ensure_ascii=False, indent=2)
                    os.replace(tmp_path, self._storage_path)
                    return True
            except Exception as e:
                logger.error("[EXPERIENCE MEMORY] Save error: %s", e)
                return False



    def _load(self):

        """从JSON加载"""

        if not os.path.exists(self._storage_path):

            return

        try:

            with open(self._storage_path, 'r', encoding='utf-8') as f:

                data = json.load(f)

            for exp_id, entry_dict in data.items():

                self._entries[exp_id] = ExperienceEntry.from_dict(entry_dict)

        except Exception as e:
            logger.error("[EXPERIENCE MEMORY] Load error: %s", e)



    def clear(self):

        """清空记忆库"""

        self._entries.clear()

        if os.path.exists(self._storage_path):

            os.remove(self._storage_path)





# ============================================================

# 任务二：基于记忆的快速决策通道

# ============================================================



@dataclass



@dataclass
class IntuitionResult:

    """直觉模式结果"""

    mode: str  # "intuition" or "deep_reasoning"

    matched_experience: Optional[ExperienceEntry] = None

    similarity: float = 0.0

    suggested_correction: Optional[str] = None

    reasoning: str = ""







class IntuitionChannel:

    """

    直觉通道 -- 基于记忆的快速决策



    在启动完整的专家并行会诊之前，先检索记忆库

    如果找到高度相似的历史经验(>0.85)，直接调用修正策略

    实现"直觉式反应"，跳过深度推理

    """



    def __init__(self, memory: ExperienceMemory,
                 encoder: SemanticEncoder):

        self.memory = memory

        self.encoder = encoder

        self._intuition_hits = 0

        self._deep_reasoning_count = 0



    def check_intuition(self, text: str,

                         verbose: bool = False) -> IntuitionResult:

        """

        检查是否有直觉可用



        返回直觉结果或深度推理建议

        """

        similar = self.memory.retrieve_similar(

            text, top_k=3, min_similarity=INTUITION_MIN_SIMILARITY

        )



        if not similar:

            self._deep_reasoning_count += 1

            return IntuitionResult(

                mode="deep_reasoning",

                reasoning="No similar experiences found, deep reasoning required"

            )



        best_entry, best_sim = similar[0]



        if best_sim >= INTUITION_THRESHOLD:

            self._intuition_hits += 1

            correction = self._adapt_correction(text, best_entry)



            if verbose:
                logger.debug("[INTUITION] Mode: INTUITION (similarity=%.3f)", best_sim)
                logger.debug("  Matched: \"%s\"", best_entry.original_text[:50])
                logger.debug("  Past fix: \"%s\"", best_entry.corrected_text[:50])
                logger.debug("  Suggested: \"%s\"", correction[:50])



            return IntuitionResult(

                mode="intuition",

                matched_experience=best_entry,

                similarity=best_sim,

                suggested_correction=correction,

                reasoning=f"Intuition match (sim={best_sim:.3f}) from "

                          f"experience {best_entry.experience_id}"

            )



        self._deep_reasoning_count += 1

        return IntuitionResult(

            mode="deep_reasoning",

            matched_experience=best_entry,

            similarity=best_sim,

            reasoning=f"Best similarity={best_sim:.3f} below threshold "
                      f"{INTUITION_THRESHOLD}, deep reasoning required"

        )



    def _adapt_correction(self, current_text: str,

                           experience: ExperienceEntry) -> str:

        """

        基于历史经验适配当前修正



        简单策略：直接使用历史修正模板

        复杂策略可加入更多语义变换

        """

        return experience.corrected_text



    def get_stats(self) -> Dict:

        total = self._intuition_hits + self._deep_reasoning_count

        hit_rate = self._intuition_hits / total if total > 0 else 0

        return {

            'intuition_hits': self._intuition_hits,

            'deep_reasoning_count': self._deep_reasoning_count,

            'intuition_hit_rate': round(hit_rate, 3)

        }





# ============================================================

# 任务三：后台经验重放与持续微调

# ============================================================



@dataclass



@dataclass
class FineTuneRecord:

    """微调记录"""

    timestamp: str

    samples_used: int

    before_score: float

    after_score: float

    improvements: List[str]

    weight_changes: Dict[str, float]







class LifelongLearner(threading.Thread):

    """

    终身学习器 -- 后台经验重放与持续微调



    在外界无任务时休眠，定时唤醒（或新经验积累到阈值时触发）



    执行操作：

    1. 从 experience_memory 中随机采样高价值经验

    2. 利用这些经验，自动调整元认知路由器的分类权重

       和蜂巢专家内部的判别器参数

    3. 训练完成后，自动用新权重平滑替换旧权重

    4. 记录微调前后的效果对比



    实现：基于"笨拙但透明"原则

    - 不使用 LoRA（无GPU/PyTorch依赖）

    - 通过调整关键词权重、类别原型文本、专家判别阈值来实现增量学习

    - 这比黑盒微调更可控、更可解释

    """



    CHECK_INTERVAL = TUNE_CHECK_INTERVAL
    MIN_EXPERIENCES_FOR_TUNE = MIN_EXPERIENCES_FOR_TUNE
    TUNE_BATCH_SIZE = TUNE_BATCH_SIZE



    def __init__(self, memory: ExperienceMemory,
                 meta_router: MetaCognitiveRouter,
                 experts: Dict,
                 stop_event: threading.Event = None,
                 verbose: bool = False):
        super().__init__(daemon=True)
        self.verbose = verbose

        self.memory = memory

        self.meta_router = meta_router

        self.experts = experts

        self._stop_event = stop_event or threading.Event()
        self._tune_history: BoundedList = BoundedList(maxlen=200)
        self._tune_count = 0

        self._new_experience_count = 0

        self._lock = threading.Lock()

        self._last_entry_count = 0



    def run(self):

        """后台线程主循环"""

        while not self._stop_event.is_set():

            self._stop_event.wait(self.CHECK_INTERVAL)

            if self._stop_event.is_set():

                break



            current_count = len(self.memory._entries)

            new_count = current_count - self._last_entry_count



            if new_count >= self.MIN_EXPERIENCES_FOR_TUNE:

                self._perform_tuning()

                self._last_entry_count = current_count



    def notify_new_experience(self):

        """通知有新经验存入"""

        with self._lock:

            self._new_experience_count += 1



    def _perform_tuning(self):

        """执行一次微调"""

        self._tune_count += 1

        timestamp = datetime.now().isoformat()



        samples = self.memory.sample_high_value(
            n=self.TUNE_BATCH_SIZE, min_value=TUNE_MIN_VALUE
        )

        if not samples:

            return



        before_score = self._evaluate_on_samples(samples)



        improvements = []

        weight_changes = {}



        # 微调1：增强元认知路由器的关键词权重

        kw_changes = self._tune_router_keywords(samples)

        if kw_changes:

            improvements.append(f"router_keywords: {len(kw_changes)} boosts")

            weight_changes.update(kw_changes)



        # 微调2：扩展类别原型文本

        proto_changes = self._tune_category_prototypes(samples)

        if proto_changes:

            improvements.append(f"category_prototypes: {proto_changes} added")

            weight_changes['prototype_additions'] = proto_changes



        # 微调3：调整专家判别阈值

        expert_changes = self._tune_expert_thresholds(samples)

        if expert_changes:

            improvements.append(f"expert_thresholds: {expert_changes} adjusted")

            weight_changes.update(expert_changes)



        after_score = self._evaluate_on_samples(samples)



        record = FineTuneRecord(

            timestamp=timestamp,

            samples_used=len(samples),

            before_score=before_score,

            after_score=after_score,

            improvements=improvements,

            weight_changes=weight_changes

        )

        self._tune_history.append(record)



        if self.verbose:
            logger.debug("[LIFELONG LEARNER] Tune #%d complete", self._tune_count)
            logger.debug("  Samples: %d", len(samples))
            logger.debug("  Score: %.3f -> %.3f", before_score, after_score)
            logger.debug("  Improvements: %s", improvements)



    def _tune_router_keywords(self, samples: List[ExperienceEntry]) -> Dict:

        """

        微调路由器关键词权重



        从成功经验中提取高频关键词，增强对应类别的触发权重

        """

        changes = {}

        for entry in samples:

            for cat, score in entry.category_scores.items():

                if score > 0.5 and cat in self.meta_router.CATEGORIES:

                    key_words = self._extract_key_words(entry.original_text)

                    for kw in key_words:

                        current_kw_lists = self._find_keyword_list_for_category(cat)

                        if current_kw_lists is not None and kw not in current_kw_lists:

                            current_kw_lists.append(kw)

                            changes[f"kw_{cat}_{kw}"] = 0.2



        return changes



    def _tune_category_prototypes(self, samples: List[ExperienceEntry]) -> int:

        """

        微调类别原型文本



        将高价值经验的原始文本作为新的原型加入对应类别

        """

        added = 0

        for entry in samples:

            top_cat = max(entry.category_scores.items(),

                          key=lambda x: x[1])[0] if entry.category_scores else None

            if top_cat and top_cat in self.meta_router.CATEGORIES:

                prototypes = self.meta_router.CATEGORIES[top_cat]['prototype_texts']

                short_text = entry.original_text[:30]

                if short_text not in prototypes and len(prototypes) < 30:

                    prototypes.append(short_text)

                    added += 1



        if added > 0:

            self.meta_router._init_category_vectors()



        return added



    def _tune_expert_thresholds(self, samples: List[ExperienceEntry]) -> Dict:

        changes = {}

        for entry in samples:

            for expert_name in entry.activated_experts:

                if expert_name in self.experts:

                    expert = self.experts[expert_name]

                    if hasattr(expert, 'discriminator'):

                        disc = expert.discriminator

                        old_threshold = disc.threshold if hasattr(disc, 'threshold') else 0.5

                        if entry.confidence > TUNE_CONFIDENCE_HIGH:
                            new_threshold = max(old_threshold - TUNE_DECREMENT, TUNE_THRESHOLD_MIN)
                        else:
                            new_threshold = min(old_threshold + TUNE_INCREMENT, TUNE_THRESHOLD_MAX)

                        if hasattr(disc, 'threshold'):

                            disc.threshold = new_threshold

                        changes[f"threshold_{expert_name}"] = round(

                            new_threshold - old_threshold, 3

                        )

        return changes



    def _evaluate_on_samples(self, samples: List[ExperienceEntry]) -> float:

        """在样本上评估当前系统表现"""

        if not samples:

            return 0.0



        scores = []

        for entry in samples:

            dispatch = self.meta_router.route_and_dispatch(

                entry.original_text, top_k=3, min_score=0.05, verbose=False

            )



            top_cats = sorted(dispatch.category_scores.items(),

                              key=lambda x: -x[1])[:2]

            top_cat_names = [c[0] for c in top_cats]



            original_top = sorted(entry.category_scores.items(),

                                  key=lambda x: -x[1])[:2]

            original_top_names = [c[0] for c in original_top]



            overlap = len(set(top_cat_names) & set(original_top_names))

            score = overlap / max(len(set(top_cat_names) | set(original_top_names)), 1)

            scores.append(score)



        return sum(scores) / len(scores) if scores else 0.0



    def _extract_key_words(self, text: str) -> List[str]:

        """从文本中提取关键词（简单实现）"""

        import jieba

        words = jieba.cut(text)

        stop = {'的', '了', '在', '是', '有', '和', '与', '也', '都',

                '就', '要', '会', '能', '可以', '应该', '这', '那',

                '他', '她', '它', '我', '你', '们', '一', '个',

                '不', '没', '上', '下', '把', '被', '又', '却'}

        return [w for w in words if len(w) >= 2 and w not in stop]



    def _find_keyword_list_for_category(self, category: str) -> Optional[List[str]]:

        """找到类别对应的关键词列表"""

        kw_map = {

            'physical_commonsense': ['燃烧', '冰冻', '融化', '火', '水', '冰'],

            'spatial_geography': ['北京', '上海', '纽约', '东京', '伦敦'],

            'emotional_psychology': ['喜欢', '讨厌', '爱', '恨', '开心'],

            'formal_logic': ['因为', '所以', '如果', '那么', '虽然'],

            'temporal_causality': ['昨天', '今天', '明天', '之前', '之后'],

            'social_norms': ['不应该', '遵守', '礼貌', '法律', '道德'],

        }

        return kw_map.get(category)



    def get_tune_history(self) -> List[FineTuneRecord]:

        return self._tune_history



    def stop(self):

        self._stop_event.set()





# ============================================================
# Prometheus-1 终极系统
# ============================================================


@dataclass
class IdentitySnapshot:
    version: str
    birth: str
    total_checks: int
    total_contradictions_found: int
    evolution_events: List[dict]
    capability_growth: Dict[str, float]
    snapshot_time: str


class SystemIdentity:
    """
    借鉴 Sophia 的系统3概念
    维护系统的长期身份和成长记录
    不只存矛盾指纹，更能追踪系统自身的"成长轨迹"
    """

    CAPABILITY_DOMAINS = {
        'physical': 'physical_commonsense',
        'geographical': 'spatial_geography',
        'emotional': 'emotional_psychology',
        'logical': 'formal_logic',
    }

    def __init__(self, version: str = "1.0.0"):
        self.identity = {
            "version": version,
            "birth": datetime.now().isoformat(),
            "total_checks": 0,
            "total_contradictions_found": 0,
            "evolution_events": [],
            "capability_growth": {
                "physical": 0.0,
                "geographical": 0.0,
                "emotional": 0.0,
                "logical": 0.0,
                "temporal": 0.0,
                "social": 0.0,
            }
        }
        self._snapshots: List[IdentitySnapshot] = []
        self._storage_path = os.path.join(
            os.path.dirname(__file__), 'system_identity.json'
        )
        self._filelock = FileLock(self._storage_path + ".lock")
        self._load()

    def record_check(self, certainty_level: str, domain: str = "general"):
        self.identity["total_checks"] += 1
        domain_key = self._map_domain(domain)
        if certainty_level in ("Verified", "VERIFIED"):
            self.identity["capability_growth"][domain_key] = round(
                self.identity["capability_growth"].get(domain_key, 0) + 0.01, 4
            )
        if certainty_level in ("Unknown", "UNKNOWN"):
            self.identity["capability_growth"][domain_key] = round(
                max(self.identity["capability_growth"].get(domain_key, 0) - 0.002, 0.0), 4
            )

    def record_contradiction(self, domain: str = "general"):
        self.identity["total_contradictions_found"] += 1

    def record_evolution(self, evolution_result: dict):
        self.identity["evolution_events"].append({
            "timestamp": datetime.now().isoformat(),
            "result": evolution_result
        })
        self._update_capability(evolution_result)
        self._save()

    def _update_capability(self, evolution_result: dict):
        improvement = evolution_result.get("improvement", 0)
        if improvement > 0:
            for domain in self.identity["capability_growth"]:
                self.identity["capability_growth"][domain] = round(
                    self.identity["capability_growth"].get(domain, 0) + improvement * 0.01, 4
                )

    def _map_domain(self, domain: str) -> str:
        mapping = {
            'physical': 'physical', 'physical_commonsense': 'physical',
            'geography': 'geographical', 'spatial_geography': 'geographical',
            'emotion': 'emotional', 'emotional_psychology': 'emotional',
            'logic': 'logical', 'formal_logic': 'logical',
            'temporal_causality': 'temporal', 'social_norms': 'social',
            'general': 'logical',
        }
        return mapping.get(domain, 'logical')

    def take_snapshot(self):
        snapshot = IdentitySnapshot(
            version=self.identity["version"],
            birth=self.identity["birth"],
            total_checks=self.identity["total_checks"],
            total_contradictions_found=self.identity["total_contradictions_found"],
            evolution_events=list(self.identity["evolution_events"]),
            capability_growth=dict(self.identity["capability_growth"]),
            snapshot_time=datetime.now().isoformat()
        )
        self._snapshots.append(snapshot)
        return snapshot

    def get_growth_report(self) -> dict:
        birth = datetime.fromisoformat(self.identity["birth"])
        age_days = (datetime.now() - birth).days
        caps = self.identity["capability_growth"]
        strongest = max(caps, key=caps.get) if caps else "none"
        weakest = min(caps, key=caps.get) if caps else "none"
        return {
            "age_days": age_days,
            "total_experience": self.identity["total_checks"],
            "total_contradictions_found": self.identity["total_contradictions_found"],
            "capabilities": dict(caps),
            "strongest_domain": strongest,
            "weakest_domain": weakest,
            "evolution_count": len(self.identity["evolution_events"]),
            "snapshot_count": len(self._snapshots),
            "recommendation": self._generate_recommendation(caps)
        }

    def _generate_recommendation(self, caps: Dict[str, float]) -> str:
        if not caps:
            return "系统尚未积累足够经验"
        weakest_domain = min(caps, key=caps.get)
        recommendations = {
            'physical': "建议增加物理常识类训练样本",
            'geographical': "建议补充地理空间类验证用例",
            'emotional': "建议强化情感心理类判断能力",
            'logical': "建议加强形式逻辑推理训练",
            'temporal': "建议增加时序因果类检查用例",
            'social': "建议扩展社会规范类知识覆盖",
        }
        return recommendations.get(weakest_domain, "建议在各领域均衡积累经验")

    def get_stats(self) -> dict:
        return self.get_growth_report()

    def _save(self):
        try:
            data = {
                "identity": self.identity,
                "snapshots": [
                    {
                        "version": s.version, "birth": s.birth,
                        "total_checks": s.total_checks,
                        "total_contradictions_found": s.total_contradictions_found,
                        "evolution_events": s.evolution_events,
                        "capability_growth": s.capability_growth,
                        "snapshot_time": s.snapshot_time,
                    }
                    for s in self._snapshots[-10:]
                ]
            }
            with self._filelock:
                with open(self._storage_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            logger.exception("[SystemIdentity] Failed to save identity data to %s", self._storage_path)

    def _load(self):
        if os.path.exists(self._storage_path):
            try:
                with open(self._storage_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                self.identity = data.get("identity", self.identity)
                for s_data in data.get("snapshots", []):
                    self._snapshots.append(IdentitySnapshot(**s_data))
            except (json.JSONDecodeError, TypeError) as e:
                logger.warning("[SystemIdentity] Failed to load identity from %s: %s", self._storage_path, e)




