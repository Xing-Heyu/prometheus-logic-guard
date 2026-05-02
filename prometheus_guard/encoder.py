"""
encoder.py - Prometheus LogicGuard
SemanticEncoder with dual backend:
  - Full: sentence-transformers/all-MiniLM-L6-v2 (requires torch, ~800MB)
  - Lightweight: sklearn TfidfVectorizer (no torch needed, ~50MB)
"""
from typing import Dict, List, Optional, Tuple
import json
import numpy as np
import os
import threading
import warnings

_GLOBAL_ST_MODEL = None
_ST_MODEL_LOCK = threading.Lock()
_LIGHTWEIGHT_MODE = os.environ.get('PROMETHEUS_LIGHTWEIGHT', '').lower() in ('1', 'true', 'yes')

_GLOBAL_ENCODER = None
_GLOBAL_ENCODER_LOCK = threading.Lock()


def get_global_encoder():
    global _GLOBAL_ENCODER
    if _GLOBAL_ENCODER is not None:
        return _GLOBAL_ENCODER
    with _GLOBAL_ENCODER_LOCK:
        if _GLOBAL_ENCODER is not None:
            return _GLOBAL_ENCODER
        _GLOBAL_ENCODER = SemanticEncoder()
        return _GLOBAL_ENCODER


def release_global_encoder():
    global _GLOBAL_ENCODER, _GLOBAL_ST_MODEL
    with _GLOBAL_ENCODER_LOCK:
        _GLOBAL_ENCODER = None
    with _ST_MODEL_LOCK:
        _GLOBAL_ST_MODEL = None


def is_lightweight_mode() -> bool:
    return _LIGHTWEIGHT_MODE


def _get_st_model():
    global _GLOBAL_ST_MODEL
    if _LIGHTWEIGHT_MODE:
        return None
    if _GLOBAL_ST_MODEL is not None:
        return _GLOBAL_ST_MODEL
    with _ST_MODEL_LOCK:
        if _GLOBAL_ST_MODEL is not None:
            return _GLOBAL_ST_MODEL
        try:
            warnings.filterwarnings("ignore")
            os.environ.setdefault('HF_HUB_OFFLINE', '1')
            os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
            from sentence_transformers import SentenceTransformer
            _GLOBAL_ST_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
            return _GLOBAL_ST_MODEL
        except Exception as e:
            import logging as _logging
            _logging.getLogger("prometheus_guard.encoder").warning(
                "sentence-transformers unavailable (%s), falling back to lightweight TF-IDF mode. "
                "Install 'pip install prometheus-logic-guard[full]' for semantic encoding.", e
            )
            return None


class LightweightEncoder:
    """TF-IDF based encoder for resource-constrained environments."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), max_features=2048)
        self._fitted = False
        self._corpus = []

    def _ensure_fitted(self, texts: List[str]):
        if not self._fitted:
            all_texts = self._corpus + list(texts)
            if len(all_texts) < 2:
                all_texts.append("placeholder text for initialization")
            self._vectorizer.fit(all_texts)
            self._fitted = True

    def encode(self, text: str):
        self._ensure_fitted([text])
        self._corpus.append(text)
        if len(self._corpus) > 2048:
            self._corpus = self._corpus[-1024:]
        vec = self._vectorizer.transform([text]).toarray()[0]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def encode_to_sparse(self, text: str):
        return self.encode(text)

    def similarity(self, text1: str, text2: str) -> float:
        if text1 == text2:
            return 1.0
        v1 = np.array(self.encode(text1))
        v2 = np.array(self.encode(text2))
        dot = np.dot(v1, v2)
        n1 = np.linalg.norm(v1)
        n2 = np.linalg.norm(v2)
        if n1 == 0 or n2 == 0:
            return 0.0
        return float(dot / (n1 * n2))

    def cosine_similarity(self, vec1, vec2) -> float:
        a = np.array(vec1)
        b = np.array(vec2)
        dot = np.dot(a, b)
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(dot / (na * nb))

    def semantic_similarity(self, text: str, concept: str) -> float:
        return self.similarity(text, concept)


class SemanticEncoder:
    """Semantic encoder with auto backend selection.

    When PROMETHEUS_LIGHTWEIGHT=1 or sentence-transformers is unavailable,
    falls back to TF-IDF based encoding.
    """

    _ENTITY_TOKENS = {'太阳', '恒星', '月亮', '石头', '铁', '火', '冰', '水',
                      '苹果', '面包', '米饭', '烤鸭', '空气', '光', '影子',
                      '闪电', '雪山', '火焰', '岩浆', '玻璃', '金属', '木头',
                      '北京', '上海', '纽约', '东京', '伦敦', '巴黎',
                      '中国', '美国', '日本', '英国', '法国', '德国',
                      'sun', 'star', 'moon', 'stone', 'iron', 'fire', 'ice', 'water',
                      'apple', 'bread', 'rice', 'air', 'light', 'shadow',
                      'lightning', 'snow', 'flame', 'lava', 'glass', 'metal', 'wood',
                      'Beijing', 'Shanghai', 'New York', 'Tokyo', 'London', 'Paris',
                      'China', 'USA', 'Japan', 'UK', 'France', 'Germany'}

    _IMPOSSIBLE_ENTITIES = {'太阳', '恒星', '石头', '铁', '火', '冰', '月亮',
                            '岩浆', '闪电', '火焰', '玻璃', '金属', '影子',
                            'sun', 'star', 'stone', 'iron', 'fire', 'ice', 'moon',
                            'lava', 'lightning', 'flame', 'glass', 'metal', 'shadow'}

    def __init__(self, encode_cache_size: int = 512):
        if _LIGHTWEIGHT_MODE:
            self._lightweight = LightweightEncoder()
            self._model = None
        else:
            self._model = _get_st_model()
            self._lightweight = None
        if self._model is None and self._lightweight is None:
            import logging
            logging.getLogger("prometheus_guard.encoder").warning(
                "sentence-transformers unavailable, falling back to lightweight TF-IDF mode. "
                "Install 'pip install prometheus-logic-guard[full]' for semantic encoding."
            )
            self._lightweight = LightweightEncoder()
        self._encode_cache: Dict[str, List[float]] = {}
        self._cache_order: List[str] = []
        self._cache_maxsize = encode_cache_size
        self._init_concept_vectors()

    @property
    def is_lightweight(self) -> bool:
        return self._lightweight is not None and self._model is None

    def encode(self, text: str):
        cached = self._encode_cache.get(text)
        if cached is not None:
            return cached
        if self._lightweight:
            result = self._lightweight.encode(text)
        else:
            result = self._model.encode(text, show_progress_bar=False).tolist()
        if len(self._encode_cache) >= self._cache_maxsize:
            oldest = self._cache_order.pop(0)
            self._encode_cache.pop(oldest, None)
        self._encode_cache[text] = result
        self._cache_order.append(text)
        return result

    def encode_to_sparse(self, text: str):
        return self.encode(text)

    def similarity(self, text1: str, text2: str) -> float:
        if text1 == text2:
            return 1.0
        if self._lightweight:
            return self._lightweight.similarity(text1, text2)

        vec1 = np.array(self.encode(text1))
        vec2 = np.array(self.encode(text2))
        base_sim = self._dense_cosine(vec1, vec2)

        diff1, diff2 = self._extract_diff_parts(text1, text2)
        if diff1 and diff2 and len(diff1) > 0 and len(diff2) > 0:
            if self._is_entity_only(diff1) and self._is_entity_only(diff2):
                diff_vec1 = np.array(self.encode(diff1))
                diff_vec2 = np.array(self.encode(diff2))
                entity_sim = self._dense_cosine(diff_vec1, diff_vec2)
                if diff1 in self._IMPOSSIBLE_ENTITIES or diff2 in self._IMPOSSIBLE_ENTITIES:
                    entity_sim *= 0.5
                return entity_sim
            diff_vec1 = np.array(self.encode(diff1))
            diff_vec2 = np.array(self.encode(diff2))
            diff_sim = self._dense_cosine(diff_vec1, diff_vec2)
            return base_sim * 0.15 + diff_sim * 0.85

        return base_sim

    def _is_entity_only(self, text: str) -> bool:
        return text in self._ENTITY_TOKENS

    def _extract_diff_parts(self, text1: str, text2: str):
        prefix_len = 0
        for i in range(min(len(text1), len(text2))):
            if text1[i] == text2[i]:
                prefix_len += 1
            else:
                break
        suffix_len = 0
        for i in range(1, min(len(text1), len(text2)) + 1):
            if text1[-i] == text2[-i]:
                suffix_len += 1
            else:
                break
        if prefix_len + suffix_len > 0 and prefix_len + suffix_len < min(len(text1), len(text2)):
            diff1 = text1[prefix_len:len(text1) - suffix_len]
            diff2 = text2[prefix_len:len(text2) - suffix_len]
            return diff1, diff2
        return None, None

    def cosine_similarity(self, vec1, vec2) -> float:
        if isinstance(vec1, dict) or isinstance(vec2, dict):
            return self.similarity(vec1.get('_text_', ''), vec2.get('_text_', ''))
        a = np.array(vec1)
        b = np.array(vec2)
        return self._dense_cosine(a, b)

    def semantic_similarity(self, text: str, concept: str) -> float:
        return self.similarity(text, concept)

    def _dense_cosine(self, a: np.ndarray, b: np.ndarray) -> float:
        dot = np.dot(a, b)
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        return float(dot / (na * nb))

    def check_semantic_conflict(self, text: str, domain: str = 'physical',
                                 threshold: float = None) -> Tuple[bool, float, str]:
        if threshold is None:
            threshold = 0.30
        concepts = self.impossible_concepts.get(domain, [])
        max_sim = 0.0
        best_concept = ""
        for concept in concepts:
            sim = self.semantic_similarity(text, concept)
            if sim > max_sim:
                max_sim = sim
                best_concept = concept
        keyword_boost = self._keyword_boost_check(text, domain)
        if keyword_boost['score'] > max_sim:
            max_sim = keyword_boost['score']
            best_concept = keyword_boost['concept']
        is_conflict = max_sim >= threshold
        return is_conflict, max_sim, best_concept

    def _init_concept_vectors(self):
        self.impossible_concepts = self._load_semantic_config().get(
            'impossible_concepts', self._default_impossible_concepts()
        )
        self._boost_patterns = self._parse_boost_patterns(
            self._load_semantic_config().get('keyword_boost_patterns', {})
        )

    @staticmethod
    def _default_impossible_concepts() -> Dict[str, List[str]]:
        return {
            'physical': [
                "不可能燃烧的东西着火", "不可能冰冻的东西结冰",
                "水着火燃烧", "冰燃烧发热", "石头走路移动",
                "impossible things burning", "fire freezing water",
            ],
            'geography': [
                "同时出现在两个遥远城市", "瞬间跨越大陆",
                "simultaneously in two distant cities", "instant teleportation",
            ],
            'logic': [
                "自相矛盾的说法", "前提和结论不一致",
                "self-contradictory statement", "premises contradict conclusion",
            ],
            'emotion': [
                "同时喜欢和讨厌", "矛盾的情感",
                "simultaneously loving and hating", "contradictory emotions",
            ],
        }

    @staticmethod
    def _load_semantic_config() -> dict:
        config_path = os.path.join(os.path.dirname(__file__), 'data', 'semantic_conflicts.json')
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    @staticmethod
    def _parse_boost_patterns(raw: dict) -> Dict[str, List[Tuple]]:
        patterns = {}
        for domain, entries in raw.items():
            patterns[domain] = [
                (e['keywords'], e['score'], e['concept']) for e in entries
            ]
        return patterns

    def _keyword_boost_check(self, text: str, domain: str) -> Dict:
        patterns = self._boost_patterns.get(domain, [])
        for keywords, score, concept in patterns:
            if all(kw in text for kw in keywords):
                return {'score': score, 'concept': concept}
        return {'score': 0.0, 'concept': ''}


class Discriminator:
    """Internal discriminator for adversarial validation of expert judgments."""

    def __init__(self, reliability_threshold: float = 0.5):
        self.threshold = reliability_threshold
        self.weights = {
            'rule_hit': 0.35,
            'semantic_score': 0.25,
            'context_richness': 0.15,
            'cross_domain_signal': 0.15,
            'confidence_calibration': 0.10,
        }

    def judge(self, judgment_features: Dict) -> Dict:
        rule_hit = judgment_features.get('rule_hit', False)
        semantic_score = judgment_features.get('semantic_score', 0.0)
        context_richness = judgment_features.get('context_richness', 0.5)
        cross_domain = judgment_features.get('cross_domain_signal', False)
        initial_confidence = judgment_features.get('initial_confidence', 0.5)

        reliability = 0.0
        if rule_hit:
            reliability += self.weights['rule_hit'] * 1.0
        else:
            reliability += self.weights['rule_hit'] * 0.2
        reliability += self.weights['semantic_score'] * min(semantic_score, 1.0)
        reliability += self.weights['context_richness'] * context_richness
        if cross_domain:
            reliability += self.weights['cross_domain_signal'] * 0.3
        else:
            reliability += self.weights['cross_domain_signal'] * 0.7
        reliability += self.weights['confidence_calibration'] * initial_confidence

        needs_second_opinion = reliability < self.threshold
        return {
            'reliability': round(reliability, 3),
            'needs_second_opinion': needs_second_opinion,
            'features': judgment_features,
            'reason': self._explain(reliability, judgment_features)
        }

    def _explain(self, reliability: float, features: Dict) -> str:
        parts = []
        if not features.get('rule_hit', False):
            parts.append("no hard rule hit")
        if features.get('semantic_score', 0) < 0.2:
            parts.append("low semantic score")
        if features.get('cross_domain_signal', False):
            parts.append("cross-domain complexity")
        if features.get('initial_confidence', 0.5) < 0.5:
            parts.append("low initial confidence")
        if reliability >= self.threshold:
            return f"Reliable ({reliability:.2f}): " + ("; ".join(parts) if parts else "strong evidence")
        else:
            return f"Unreliable ({reliability:.2f}): " + "; ".join(parts) + " -> need second opinion"
