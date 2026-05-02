"""
router.py - Prometheus LogicGuard
MetaCognitiveRouter + Router (legacy elector) + ParallelConsultationEngine.
"""
import json
import math
import os
import re
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from prometheus_guard.encoder import SemanticEncoder, get_global_encoder
from prometheus_guard.logger import get_logger
from prometheus_guard.commonsense import CommonsenseKB
from prometheus_guard.schemas import BoundedList
from prometheus_guard.experts.base import ExpertJudgment

logger = get_logger("prometheus_guard.router")


@dataclass
class RoutingDecision:
    """Routing decision for legacy Router."""
    segment: str
    complexity_score: float
    domain: str
    domain_scores: Dict[str, float]
    should_inspect: bool
    reason: str


class Router:
    """Legacy elector/router - lightweight text classification and complexity scoring."""

    DEFAULT_DOMAIN_SCORE = 0.25
    DOMAIN_ACTIVATION_THRESHOLD = 0.3
    DOMAIN_STRONG_SIGNAL = 0.6
    CAUSAL_COMPLEXITY_WEIGHT = 0.2
    NEGATION_WEIGHT = 0.05
    NEGATION_MAX = 0.2
    NUMBER_WEIGHT = 0.03
    NUMBER_MAX = 0.15

    COMPLEXITY_SIGNALS = {
        'high': {
            'keywords': [
                '因为', '所以', '如果', '那么', '虽然', '但是',
                '因此', '由于', '既然', '否则', '不仅', '而且',
                '然而', '不过', '尽管', '除非', '假设', '推论',
                '证明', '推导', '矛盾', '悖论', '必然', '不可能',
                '一定', '必须', '只能', '绝对', '毫无疑问',
                'because', 'therefore', 'if', 'then', 'however',
                'although', 'since', 'unless', 'contradiction',
            ],
            'weight': 0.3
        },
        'medium': {
            'keywords': [
                '但是', '而且', '同时', '另外', '相反', '反之',
                '首先', '其次', '最后', '总之', '综上', '也就是说',
                '换句话说', '具体来说', '例如', '比如',
                '意味着', '说明', '表明', '反映', '导致',
                '从而', '进而', '以至于', '使得', '造成',
            ],
            'weight': 0.2
        },
        'low': {
            'keywords': ['的', '了', '在', '是', '有', '和', '与', '也',
                         '都', '就', '要', '会', '能', '可以', '应该'],
            'weight': 0.02
        }
    }

    DOMAIN_SIGNALS = {
        'physical': {
            'keywords': [
                '燃烧', '冰冻', '融化', '沸腾', '蒸发', '凝固',
                '冷', '热', '温度', '热量', '能量', '速度',
                '重', '轻', '快', '慢', '高', '低',
                '火', '水', '冰', '风', '雨', '雪', '雷',
                '太阳', '月亮', '星星', '地球',
                '物理', '力学', '引力', '浮力', '压力',
                '燃烧了', '着火了', '冰冻了', '融化了',
                '飞', '游',
            ],
            'weight': 1.0
        },
        'geography': {
            'keywords': [
                '北京', '上海', '纽约', '东京', '伦敦', '巴黎',
                '中国', '美国', '日本', '英国', '法国',
                '城市', '国家', '省份', '地区', '大陆',
                '位于', '在', '从', '到', '出发', '到达',
                '距离', '方向', '东', '西', '南', '北',
                '旅行', '出差', '搬家', '居住',
                '东方明珠', '长城', '迪士尼',
            ],
            'weight': 1.0
        },
        'emotion': {
            'keywords': [
                '喜欢', '讨厌', '爱', '恨', '开心', '难过',
                '生气', '害怕', '惊讶', '失望', '感动', '愤怒',
                '觉得', '认为', '相信', '希望', '担心', '期待',
                '心情', '感受', '态度', '观点', '看法',
                '故意', '无意', '故意地', '不小心',
                '想要', '打算', '计划', '决定',
                '应该', '不应该', '必须', '不能',
            ],
            'weight': 1.0
        },
        'logic': {
            'keywords': [
                '因为', '所以', '如果', '那么', '虽然', '但是',
                '因此', '由于', '既然', '否则',
                '证明', '推导', '矛盾', '悖论',
                '必然', '可能', '不可能', '一定',
                '所有', '有些', '没有', '存在',
                '等于', '大于', '小于', '超过',
                '时间', '之前', '之后', '同时',
                '昨天', '今天', '明天', '以前', '以后',
                '首先', '其次', '最后', '总之',
                '推理', '论证', '假设', '前提', '结论',
            ],
            'weight': 1.0
        }
    }

    COMPLEXITY_THRESHOLD = 0.3

    def __init__(self):
        self._compile_patterns()

    def _compile_patterns(self):
        self._complexity_patterns = {}
        for level, config in self.COMPLEXITY_SIGNALS.items():
            patterns = [re.compile(re.escape(kw)) for kw in config['keywords']]
            self._complexity_patterns[level] = {'patterns': patterns, 'weight': config['weight']}

        self._domain_patterns = {}
        for domain, config in self.DOMAIN_SIGNALS.items():
            patterns = [re.compile(re.escape(kw)) for kw in config['keywords']]
            self._domain_patterns[domain] = {'patterns': patterns, 'weight': config['weight']}

    def score_complexity(self, text: str) -> float:
        score = 0.0
        for level, config in self._complexity_patterns.items():
            match_count = sum(len(p.findall(text)) for p in config['patterns'])
            score += match_count * config['weight']
        sentence_count = max(1, len(re.split(r'[。！？，；]', text)))
        causal_count = len(re.findall(r'因为|所以|如果|那么|虽然|但是|因此|由于', text))
        if sentence_count > 0:
            score += (causal_count / sentence_count) * self.CAUSAL_COMPLEXITY_WEIGHT
        negation_count = len(re.findall(r'不|没|无|非|否|未|别|莫|勿', text))
        score += min(negation_count * self.NEGATION_WEIGHT, self.NEGATION_MAX)
        number_count = len(re.findall(r'\d+|几|多|少|多少|一些|许多|大量', text))
        score += min(number_count * self.NUMBER_WEIGHT, self.NUMBER_MAX)
        return min(score, 1.0)

    def score_domain(self, text: str) -> Dict[str, float]:
        raw_scores = {}
        for domain, config in self._domain_patterns.items():
            score = sum(len(p.findall(text)) for p in config['patterns'])
            raw_scores[domain] = score * config['weight']
        total = sum(raw_scores.values())
        if total == 0:
            return {d: self.DEFAULT_DOMAIN_SCORE for d in raw_scores}
        return {d: s / total for d, s in raw_scores.items()}

    def route(self, text: str) -> RoutingDecision:
        complexity = self.score_complexity(text)
        domain_scores = self.score_domain(text)
        best_domain = max(domain_scores, key=domain_scores.get)
        best_score = domain_scores[best_domain]
        if best_score < self.DOMAIN_ACTIVATION_THRESHOLD:
            best_domain = 'general'

        should_inspect = complexity >= self.COMPLEXITY_THRESHOLD
        reason = ''
        max_domain_score = max(domain_scores.values()) if domain_scores else 0

        if not should_inspect and max_domain_score >= self.DOMAIN_STRONG_SIGNAL:
            if self._has_domain_relevant_content(text, best_domain):
                should_inspect = True
                reason = f"Complexity={complexity:.2f}(<{self.COMPLEXITY_THRESHOLD}), but strong domain signal ({best_domain}={max_domain_score:.2f})"

        if not should_inspect:
            isa_patterns = ['是一种', '是', '属于', '叫做', '称为']
            for pattern in isa_patterns:
                if pattern in text and len(text) > len(pattern) + 2:
                    should_inspect = True
                    reason = f"Complexity={complexity:.2f}(<{self.COMPLEXITY_THRESHOLD}), but contains '{pattern}' pattern"
                    break

        if should_inspect and reason == '':
            reason = f"Complexity={complexity:.2f}(>={self.COMPLEXITY_THRESHOLD}), domain={best_domain}"
        elif not should_inspect:
            reason = f"Complexity={complexity:.2f}(<{self.COMPLEXITY_THRESHOLD}), skip deep inspection"

        return RoutingDecision(
            segment=text, complexity_score=complexity, domain=best_domain,
            domain_scores=domain_scores, should_inspect=should_inspect, reason=reason
        )

    def route_segments(self, text: str) -> List[RoutingDecision]:
        segments = re.split(r'[。！？；]', text)
        segments = [s.strip() for s in segments if s.strip()]
        return [self.route(seg) for seg in segments]

    def _has_domain_relevant_content(self, text: str, domain: str) -> bool:
        domain_entities = {
            'physical': ['火', '火焰', '水', '冰', '太阳', '月亮', '石头', '铁',
                         '冰箱', '燃烧', '冰冻', '融化', '吃', '喝', '飞', '游',
                         '走', '跑', '烧', '着火'],
            'geography': ['北京', '上海', '纽约', '东京', '伦敦', '巴黎',
                          '中国', '美国', '日本', '英国', '法国',
                          '位于', '出发', '到达', '居住', '上班'],
            'emotion': ['喜欢', '讨厌', '爱', '恨', '开心', '难过',
                        '觉得', '认为', '相信', '希望', '担心',
                        '故意', '应该', '不应该', '必须'],
            'logic': ['因为', '所以', '如果', '那么', '虽然', '但是',
                      '因此', '由于', '证明', '矛盾', '必然', '不可能',
                      '等于', '大于', '小于', '所有', '有些'],
        }
        entities = domain_entities.get(domain, [])
        return any(entity in text for entity in entities)


@dataclass
class TaskDistribution:
    """Task distribution from metacognitive routing."""
    text: str
    category_scores: Dict[str, float]
    activated_experts: List[str]
    complexity_score: float
    dispatch_plan: Dict[str, float]
    reasoning: str


class MetaCognitiveRouter:
    """Metacognitive router - the system's 'cerebral cortex'."""

    CATEGORIES = {
        'physical_commonsense': {
            'description': 'Physical commonsense: force, heat, light, electricity, states of matter, motion, energy',
            'prototype_texts': [
                "火焰燃烧冰块融化", "水不能着火", "石头不能走路",
                "太阳发光发热", "冰是冷的水是湿的", "闪电劈中树木",
                "用手电筒的光钉住影子", "物体自由落体加速",
                "铁比棉花重", "冰在零度以下保持固态",
                "闪电融化雪山冰冻", "火焰冰冻制冷",
                "人不能飞", "鱼在水里游", "鸟在天空飞",
            ],
            'expert': 'NSPhysicsExpert',
        },
        'spatial_geography': {
            'description': 'Spatial geography: location, distance, direction, cities, countries, travel',
            'prototype_texts': [
                "北京位于中国", "纽约在美国", "东京是日本首都",
                "从北京到纽约很远", "上海东方明珠", "长城在中国",
                "步行从北京到纽约", "城市之间的距离",
                "他从一个城市出发到另一个城市",
                "巴黎在法国伦敦在英国", "中国和美国的距离",
            ],
            'expert': 'NSGeographyExpert',
        },
        'emotional_psychology': {
            'description': 'Emotional psychology: emotions, motivation, behavior, relationships, mental states',
            'prototype_texts': [
                "他既喜欢又讨厌", "她开心地哭了", "矛盾的情感",
                "感觉如坠冰窖", "被烈火包围", "内心挣扎",
                "既爱又恨", "悲喜交加", "心理矛盾",
                "他决定放弃但又不甘心", "愤怒中带着悲伤",
            ],
            'expert': 'NSEmotionExpert',
        },
        'formal_logic': {
            'description': 'Formal logic: reasoning, contradiction, causality, conditions, argumentation',
            'prototype_texts': [
                "因为所以因此", "如果那么", "虽然但是",
                "自相矛盾的说法", "前提和结论不一致",
                "所有鸟都会飞企鹅不是鸟", "逻辑推理错误",
                "如果A则B非B则非A", "三段论推理",
            ],
            'expert': 'NSLogicExpert',
        },
        'temporal_causality': {
            'description': 'Temporal causality: time order, causal relations, duration',
            'prototype_texts': [
                "昨天今天明天", "之前之后同时", "先发生后发生",
                "因为下雨所以带伞", "时间顺序颠倒",
                "昨天发生的事影响了今天", "因果倒置",
                "先有因后有果", "时间线矛盾",
            ],
            'expert': 'NSLogicExpert',
        },
        'social_norms': {
            'description': 'Social norms: morality, law, customs, etiquette, roles',
            'prototype_texts': [
                "不应该偷东西", "遵守交通规则", "礼貌待人",
                "法律规定", "社会习俗", "道德约束",
                "他违反了规则", "不合礼仪的行为",
            ],
            'expert': 'NSEmotionExpert',
        },
        'medical': {
            'description': 'Medical commonsense: diagnosis, treatment, medication, surgery, human body',
            'prototype_texts': [
                "医生诊断病人", "抗生素治疗感染", "手术切除肿瘤",
                "病毒引起感冒", "疫苗预防疾病", "心脏移植手术",
                "骨折需要石膏固定", "糖尿病需要控制血糖",
                "doctor diagnoses patient", "antibiotics treat infection",
                "surgery removes tumor", "virus causes cold",
                "vaccine prevents disease", "heart transplant",
            ],
            'expert': 'NSMedicalExpert',
        },
        'legal': {
            'description': 'Legal commonsense: law, crime, court, contract, rights',
            'prototype_texts': [
                "法院判他有罪", "律师辩护被告", "证据证明犯罪",
                "合同具有法律效力", "法律保护公民权利",
                "刑法惩罚犯罪", "民事诉讼赔偿",
                "court finds guilty", "lawyer defends client",
                "evidence proves crime", "contract is legally binding",
                "law protects rights", "criminal punishment",
            ],
            'expert': 'NSLegalExpert',
        },
        'financial': {
            'description': 'Financial commonsense: investment, market, banking, insurance, tax',
            'prototype_texts': [
                "投资股票有风险", "银行存款有利息", "贷款需要还本付息",
                "保险不能覆盖所有风险", "缴纳税款是公民义务",
                "通货膨胀导致货币贬值", "收益越高风险越大",
                "investing in stocks carries risk", "bank deposits earn interest",
                "loans must be repaid with interest", "insurance cannot cover everything",
                "paying taxes is a duty", "inflation devalues currency",
                "higher returns mean higher risk",
            ],
            'expert': 'NSFinancialExpert',
        },
    }

    COMPLEXITY_SIGNALS = {
        'high': ['因为', '所以', '如果', '那么', '虽然', '但是', '因此',
                 '由于', '既然', '否则', '矛盾', '悖论', '不可能', '必然'],
        'medium': ['而且', '同时', '另外', '相反', '首先', '其次', '最后',
                   '总之', '意味着', '导致', '从而'],
    }

    def __init__(self):
        self.encoder = get_global_encoder()
        self._category_vectors: Dict[str, Dict[str, float]] = {}
        self._keyword_config = self._load_keyword_config()
        self._init_category_vectors()

    def _load_keyword_config(self) -> dict:
        config_path = os.path.join(os.path.dirname(__file__), 'data', 'router_keywords.json')
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning("Failed to load router_keywords.json: %s", e)
            return {"boost_per_keyword": 0.2, "categories": {}}

    def _init_category_vectors(self):
        for cat_name, cat_config in self.CATEGORIES.items():
            combined_text = " ".join(cat_config['prototype_texts'])
            self._category_vectors[cat_name] = self.encoder.encode(combined_text)

    def route_and_dispatch(self, text: str, top_k: int = 3,
                            min_score: float = 0.1,
                            verbose: bool = False) -> TaskDistribution:
        text_vector = self.encoder.encode(text)
        category_scores = {}
        for cat_name, cat_vector in self._category_vectors.items():
            sim = self.encoder.cosine_similarity(text_vector, cat_vector)
            category_scores[cat_name] = round(sim, 4)

        keyword_boosts = self._keyword_boost(text)
        for cat, boost in keyword_boosts.items():
            if cat in category_scores:
                category_scores[cat] = min(category_scores[cat] + boost, 1.0)

        category_scores = self._softmax_normalize(category_scores, temperature=0.3)

        sorted_cats = sorted(category_scores.items(), key=lambda x: -x[1])
        activated = []
        dispatch_plan = {}

        for cat_name, score in sorted_cats[:top_k]:
            if score >= min_score:
                expert = self.CATEGORIES[cat_name]['expert']
                if expert not in activated:
                    activated.append(expert)
                    dispatch_plan[expert] = score

        complexity = self._score_complexity(text)
        reasoning = self._generate_reasoning(category_scores, activated, complexity)

        if verbose:
            logger.debug("[META-ROUTER] Dispatch plan:")
            for cat, score in sorted_cats[:5]:
                expert = self.CATEGORIES[cat]['expert']
                logger.debug("  %s: %.3f -> %s", cat, score, expert)
            logger.debug("  Activated: %s", activated)
            logger.debug("  Complexity: %.2f", complexity)

        return TaskDistribution(
            text=text, category_scores=category_scores,
            activated_experts=activated, complexity_score=complexity,
            dispatch_plan=dispatch_plan, reasoning=reasoning
        )

    def _softmax_normalize(self, scores: Dict[str, float],
                            temperature: float = 0.3) -> Dict[str, float]:
        exp_scores = {k: math.exp(v / temperature) for k, v in scores.items()}
        total = sum(exp_scores.values())
        if total == 0:
            return {k: 1.0 / len(scores) for k in scores}
        return {k: round(v / total, 4) for k, v in exp_scores.items()}

    def _keyword_boost(self, text: str) -> Dict[str, float]:
        boosts = defaultdict(float)
        boost_per_kw = self._keyword_config.get("boost_per_keyword", 0.2)
        categories = self._keyword_config.get("categories", {})

        for cat_name, cat_config in categories.items():
            for kw in cat_config.get("keywords", []):
                if kw in text:
                    boosts[cat_name] += boost_per_kw

        return dict(boosts)

    def _score_complexity(self, text: str) -> float:
        score = 0.0
        for kw in self.COMPLEXITY_SIGNALS['high']:
            if kw in text:
                score += 0.15
        for kw in self.COMPLEXITY_SIGNALS['medium']:
            if kw in text:
                score += 0.08
        return min(score, 1.0)

    def _generate_reasoning(self, scores, activated, complexity) -> str:
        top_cats = sorted(scores.items(), key=lambda x: -x[1])[:3]
        parts = [f"{cat}={score:.2f}" for cat, score in top_cats]
        return f"Top categories: [{', '.join(parts)}] -> experts: {activated} | complexity: {complexity:.2f}"


@dataclass
class ConsultationResult:
    """Consultation result from a single expert."""
    expert_name: str
    category: str
    relevance_weight: float
    judgments: List[ExpertJudgment]
    verdict: str


@dataclass
class ArbitrationResult:
    """Final arbitration result from parallel consultation."""
    text: str
    consultation_results: List[ConsultationResult]
    weighted_scores: Dict[str, float]
    final_verdict: str
    confidence: float
    reasoning: str
    commonsense_override: Optional[Dict] = None


class ParallelConsultationEngine:
    """Parallel consultation + weighted voting arbitration engine."""

    MAX_WORKERS = 4
    PER_EXPERT_TIMEOUT = 30.0
    OVERALL_TIMEOUT = 60.0
    HIGH_CONFIDENCE = 0.7
    COMMONSENSE_RELIABILITY = 0.9
    COMMONSENSE_RELEVANCE = 0.8
    OVERRIDE_THRESHOLD = 0.85

    def __init__(self, experts: Dict, commonsense_kb: CommonsenseKB):
        self.experts = experts
        self.commonsense_kb = commonsense_kb
        self._arbitration_log = BoundedList(maxlen=500)
        self._log_lock = threading.Lock()

    def parallel_consult(self, text: str, dispatch_plan: Dict[str, float],
                          verbose: bool = True) -> ArbitrationResult:
        if verbose:
            logger.debug("[PARALLEL CONSULT] Dispatching to %d experts...", len(dispatch_plan))

        consultation_results = []
        with ThreadPoolExecutor(max_workers=self.MAX_WORKERS) as executor:
            futures = {}
            for expert_name, relevance in dispatch_plan.items():
                expert = self.experts.get(expert_name)
                if expert:
                    future = executor.submit(self._consult_expert, expert, text, relevance)
                    futures[future] = expert_name

            done, not_done = wait(futures.keys(), timeout=self.OVERALL_TIMEOUT)
            for future in not_done:
                future.cancel()
                exp_name = futures.get(future, 'unknown')
                if verbose:
                    logger.debug("  [%s] CANCELLED (overall timeout %.0fs)", exp_name, self.OVERALL_TIMEOUT)

            for future in done:
                expert_name = futures[future]
                try:
                    result = future.result(timeout=5.0)
                    consultation_results.append(result)
                    if verbose:
                        n_judgments = len(result.judgments)
                        logger.debug("  [%s] %s (relevance=%.2f, issues=%d)",
                                     result.expert_name, result.verdict,
                                     result.relevance_weight, n_judgments)
                except Exception as e:
                    if verbose:
                        logger.debug("  [%s] ERROR: %s", expert_name, e)

        arbitration = self._weighted_voting_arbitration(text, consultation_results, verbose)

        if arbitration.final_verdict == "no_issue":
            cs_check = self._commonsense_precheck(text, verbose)
            if cs_check:
                arbitration = cs_check

        with self._log_lock:
            self._arbitration_log.append(arbitration)
        return arbitration

    def _consult_expert(self, expert, text: str, relevance: float) -> ConsultationResult:
        judgments = expert.inspect_segment(text, debug=False)
        if judgments:
            max_conf = max(j.confidence for j in judgments)
            verdict = "contradiction_found" if max_conf >= self.HIGH_CONFIDENCE else "uncertain"
        else:
            verdict = "no_issue"
        return ConsultationResult(
            expert_name=expert.name, category=expert.domain,
            relevance_weight=relevance, judgments=judgments, verdict=verdict
        )

    def _commonsense_precheck(self, text: str, verbose: bool) -> Optional[ArbitrationResult]:
        cs_result = self.commonsense_kb.query_commonsense_weight(text)
        if cs_result['verdict'] == 'unreasonable':
            if verbose:
                logger.debug("[COMMONSENSE PRECHECK] Override: weight=%.2f source=%s -> UNREASONABLE",
                             cs_result['weight'], cs_result['source'])
            fake_judgment = ExpertJudgment(
                problem="commonsense_violation",
                detail=f"Commonsense KB: {cs_result['query']} weight={cs_result['weight']:.2f} ({cs_result['source']})",
                confidence=1.0 - cs_result['weight'],
                domain="commonsense", expert_name="CommonsenseKB",
                source="commonsense_precheck", rule_hit=False,
                semantic_score=1.0 - cs_result['weight'],
                reliability=self.COMMONSENSE_RELIABILITY, needs_second_opinion=False,
                discrimination_reason="",
                review_trace=["commonsense_precheck"]
            )
            return ArbitrationResult(
                text=text,
                consultation_results=[ConsultationResult(
                    expert_name="CommonsenseKB", category="commonsense",
                    relevance_weight=self.COMMONSENSE_RELEVANCE, judgments=[fake_judgment],
                    verdict="contradiction_found"
                )],
                weighted_scores={"CommonsenseKB": 1.0 - cs_result['weight']},
                final_verdict="confirmed_contradiction",
                confidence=1.0 - cs_result['weight'],
                reasoning=f"Commonsense override: {cs_result['source']} weight={cs_result['weight']:.2f}",
                commonsense_override=cs_result
            )
        return None

    def _weighted_voting_arbitration(self, text: str, results: List[ConsultationResult],
                                      verbose: bool) -> ArbitrationResult:
        weighted_scores = {}
        for result in results:
            weight = result.relevance_weight
            for judgment in result.judgments:
                weighted_score = judgment.confidence * weight
                expert_key = f"{result.expert_name}"
                weighted_scores[expert_key] = max(
                    weighted_scores.get(expert_key, 0), weighted_score
                )

        contradiction_votes = sum(1 for r in results if r.verdict == "contradiction_found")
        no_issue_votes = sum(1 for r in results if r.verdict == "no_issue")
        uncertain_votes = sum(1 for r in results if r.verdict == "uncertain")
        total_votes = len(results)
        total_weighted_score = sum(weighted_scores.values()) if weighted_scores else 0
        max_possible = sum(r.relevance_weight for r in results) if results else 1
        normalized_score = total_weighted_score / max_possible if max_possible > 0 else 0

        commonsense_override = None

        if contradiction_votes >= 2:
            final_verdict = "confirmed_contradiction"
            confidence = normalized_score
            reasoning = f"{contradiction_votes}/{total_votes} experts found contradictions (weighted={normalized_score:.2f})"
            cs_result = self.commonsense_kb.query_commonsense_weight(text)
            commonsense_override = cs_result
            if cs_result['verdict'] == 'reasonable' and cs_result['weight'] > self.OVERRIDE_THRESHOLD:
                final_verdict = "no_issue"
                confidence = 1.0 - normalized_score * 0.5
                reasoning += f" | Commonsense override: {cs_result['source']} weight={cs_result['weight']:.2f} -> REASONABLE"
        elif contradiction_votes == 1 and uncertain_votes >= 1:
            final_verdict = "possible_issue"
            confidence = normalized_score * 0.8
            reasoning = f"1 expert found issue, {uncertain_votes} uncertain (weighted={normalized_score:.2f})"
        elif contradiction_votes == 1 and no_issue_votes >= 1:
            final_verdict = "ambiguous"
            confidence = normalized_score * 0.5
            reasoning = f"Experts disagree: {contradiction_votes} found, {no_issue_votes} clean (weighted={normalized_score:.2f})"
            cs_result = self.commonsense_kb.query_commonsense_weight(text)
            commonsense_override = cs_result
            if cs_result['verdict'] == 'unreasonable':
                final_verdict = "confirmed_contradiction"
                confidence = max(confidence, 1 - cs_result['weight'])
                reasoning += f" | Commonsense override: {cs_result['source']} weight={cs_result['weight']:.2f} -> UNREASONABLE"
            elif cs_result['verdict'] == 'reasonable':
                final_verdict = "no_issue"
                reasoning += f" | Commonsense override: {cs_result['source']} weight={cs_result['weight']:.2f} -> REASONABLE"
            else:
                final_verdict = "possible_issue"
                confidence = normalized_score * 0.7
                reasoning += f" | Commonsense unknown, defaulting to possible_issue"
        elif contradiction_votes == 1 and no_issue_votes == 0 and uncertain_votes == 0:
            cs_result = self.commonsense_kb.query_commonsense_weight(text)
            commonsense_override = cs_result
            if cs_result['verdict'] == 'unreasonable':
                final_verdict = "confirmed_contradiction"
                confidence = max(normalized_score, 1 - cs_result['weight'])
                reasoning = f"1 expert found issue + commonsense confirms (weight={cs_result['weight']:.2f})"
            elif cs_result['verdict'] == 'reasonable':
                final_verdict = "no_issue"
                confidence = 1.0 - normalized_score * 0.3
                reasoning = f"1 expert found issue but commonsense overrides: {cs_result['source']} weight={cs_result['weight']:.2f}"
            else:
                final_verdict = "possible_issue"
                confidence = normalized_score * 0.7
                reasoning = f"1 expert found issue, no dissent (weighted={normalized_score:.2f})"
        elif uncertain_votes >= 2:
            final_verdict = "possible_issue"
            confidence = normalized_score * 0.6
            reasoning = f"{uncertain_votes}/{total_votes} experts uncertain (weighted={normalized_score:.2f})"
        else:
            final_verdict = "no_issue"
            confidence = 1.0 - normalized_score
            reasoning = f"No contradictions found (weighted={normalized_score:.2f})"

        if verbose:
            logger.debug("[ARBITRATION] Verdict: %s", final_verdict)
            logger.debug("  Confidence: %.2f", confidence)
            logger.debug("  Votes: contradiction=%d, no_issue=%d, uncertain=%d",
                         contradiction_votes, no_issue_votes, uncertain_votes)
            logger.debug("  Reasoning: %s", reasoning)
            if commonsense_override:
                logger.debug("  Commonsense: weight=%.2f from %s",
                             commonsense_override['weight'], commonsense_override['source'])

        return ArbitrationResult(
            text=text, consultation_results=results,
            weighted_scores=weighted_scores, final_verdict=final_verdict,
            confidence=confidence, reasoning=reasoning,
            commonsense_override=commonsense_override
        )

    def get_arbitration_log(self) -> List[ArbitrationResult]:
        with self._log_lock:
            return list(self._arbitration_log)
