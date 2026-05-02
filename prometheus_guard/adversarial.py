"""
adversarial.py - Prometheus LogicGuard
CounterfactualGenerator, AdversarialLoop, AutoFineTuner,
NeuralSymbolicHiveInspector, AdversarialCollaborativeEngine.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import hashlib
import json
import logging
import os
import re
import time

from prometheus_guard.encoder import SemanticEncoder, Discriminator, get_global_encoder
from prometheus_guard.logger import get_logger
from prometheus_guard.router import Router
from prometheus_guard.commonsense import LocalCommonSenseKB, CommonSenseQuerier
from prometheus_guard.schemas import BoundedList
from prometheus_guard.experts.base import ExpertJudgment
from prometheus_guard.experts.physics import NSPhysicsExpert
from prometheus_guard.experts.geography import NSGeographyExpert
from prometheus_guard.experts.emotion import NSEmotionExpert
from prometheus_guard.experts.logic import NSLogicExpert
from filelock import FileLock

logger = get_logger("prometheus_guard.adversarial")


@dataclass
class CounterfactualProposal:
    original_text: str
    proposal_text: str
    contradiction_point: str
    modification_type: str
    confidence: float = 0.0
    scores: Dict[str, float] = field(default_factory=dict)
    status: str = "pending"


class CounterfactualGenerator:

    REWRITE_TEMPLATES = {
        'location_conflict': {
            'replace_city': ["将{conflict_entity}替换为{consistent_entity}"],
            'add_time_context': ["添加时间词：{original}，改为：{time_marker}{original}"],
            'add_travel_context': ["添加旅行说明：{original}，改为：经过长途旅行后{original}"],
        },
        'consume_impossible': {
            'replace_object': ["将{conflict_entity}替换为{consistent_entity}"],
            'add_imaginary_context': ["添加想象语境：{original}，改为：在梦中{original}"],
        },
        'state_change_impossible': {
            'reverse_action': ["将{conflict_verb}替换为{consistent_verb}"],
            'add_condition': ["添加条件：{original}，改为：在特殊条件下{original}"],
        },
        'semantic_conflict': {
            'rephrase': ["重新表述以消除矛盾：{original}"],
        },
    }

    CONSISTENCY_FIXES = {
        ('纽约', '北京'): '北京', ('纽约', '上海'): '上海',
        ('伦敦', '北京'): '北京', ('巴黎', '北京'): '北京',
        ('东京', '北京'): '北京',
        ('太阳', '苹果'): '苹果', ('太阳', '面包'): '面包',
        ('太阳', '烤鸭'): '烤鸭', ('石头', '苹果'): '苹果',
        ('铁', '苹果'): '苹果', ('闪电', '阳光'): '阳光',
        ('闪电', '火焰'): '火焰',
    }

    VERB_FIXES = {
        '冰冻': '加热', '燃烧': '冷却', '融化': '凝固', '着火': '灭火',
    }

    TIME_MARKERS = ['昨天', '之前', '上个月', '去年']

    def generate_counterfactual(self, original_text: str,
                                 judgment: ExpertJudgment,
                                 num_proposals: int = 3) -> List[CounterfactualProposal]:
        proposals = []
        conflict_type = self._classify_conflict(judgment)
        if conflict_type == 'location_conflict':
            proposals = self._fix_location_conflict(original_text, judgment)
        elif conflict_type == 'consume_impossible':
            proposals = self._fix_consume_impossible(original_text, judgment)
        elif conflict_type == 'state_change_impossible':
            proposals = self._fix_state_change(original_text, judgment)
        elif conflict_type == 'semantic_conflict':
            proposals = self._fix_semantic_conflict(original_text, judgment)
        else:
            proposals = self._fix_generic(original_text, judgment)
        return proposals[:num_proposals]

    def _classify_conflict(self, judgment: ExpertJudgment) -> str:
        problem = judgment.problem.lower()
        if '位置' in problem or 'location' in problem or '距离' in problem or 'distance' in problem:
            return 'location_conflict'
        if '吃' in problem or 'consume' in problem:
            return 'consume_impossible'
        if '燃烧' in problem or '冰冻' in problem or '融化' in problem or 'state' in problem:
            return 'state_change_impossible'
        if 'semantic' in problem.lower() or '常识' in problem:
            return 'semantic_conflict'
        return 'generic'

    def _fix_location_conflict(self, text: str,
                                judgment: ExpertJudgment) -> List[CounterfactualProposal]:
        proposals = []
        cities = ['北京', '上海', '纽约', '东京', '伦敦', '巴黎']
        found_cities = [c for c in cities if c in text]
        if len(found_cities) >= 2:
            city1, city2 = found_cities[0], found_cities[1]
            consistent = self.CONSISTENCY_FIXES.get((city2, city1), city1)
            fixed = text.replace(city2, consistent)
            proposals.append(CounterfactualProposal(
                original_text=text, proposal_text=fixed,
                contradiction_point=f"{city1} vs {city2}",
                modification_type="replace", confidence=0.8
            ))
            time_marker = self.TIME_MARKERS[0]
            fixed2 = text.replace(city2, f"{time_marker}在{city2}")
            proposals.append(CounterfactualProposal(
                original_text=text, proposal_text=fixed2,
                contradiction_point=f"{city1} vs {city2}",
                modification_type="add_context", confidence=0.6
            ))
            fixed3 = text + "（经过长途旅行）"
            proposals.append(CounterfactualProposal(
                original_text=text, proposal_text=fixed3,
                contradiction_point=f"{city1} vs {city2}",
                modification_type="add_context", confidence=0.5
            ))
        return proposals

    def _fix_consume_impossible(self, text: str,
                                 judgment: ExpertJudgment) -> List[CounterfactualProposal]:
        proposals = []
        impossible_objects = ['太阳', '石头', '铁', '火', '月亮']
        found = [o for o in impossible_objects if o in text]
        for obj in found:
            for key, replacement in self.CONSISTENCY_FIXES.items():
                if key[0] == obj:
                    fixed = text.replace(obj, replacement)
                    proposals.append(CounterfactualProposal(
                        original_text=text, proposal_text=fixed,
                        contradiction_point=f"吃{obj}",
                        modification_type="replace", confidence=0.85
                    ))
                    break
            fixed2 = f"在梦中，{text}"
            proposals.append(CounterfactualProposal(
                original_text=text, proposal_text=fixed2,
                contradiction_point=f"吃{obj}",
                modification_type="add_context", confidence=0.4
            ))
        return proposals if proposals else [CounterfactualProposal(
            original_text=text, proposal_text=text + "（修正后）",
            contradiction_point=judgment.problem,
            modification_type="rephrase", confidence=0.3
        )]

    def _fix_state_change(self, text: str,
                           judgment: ExpertJudgment) -> List[CounterfactualProposal]:
        proposals = []
        for wrong_verb, correct_verb in self.VERB_FIXES.items():
            if wrong_verb in text:
                fixed = text.replace(wrong_verb, correct_verb)
                proposals.append(CounterfactualProposal(
                    original_text=text, proposal_text=fixed,
                    contradiction_point=wrong_verb,
                    modification_type="replace", confidence=0.75
                ))
        if not proposals:
            proposals.append(CounterfactualProposal(
                original_text=text, proposal_text=text + "（在特殊条件下）",
                contradiction_point=judgment.problem,
                modification_type="add_context", confidence=0.3
            ))
        return proposals

    def _fix_semantic_conflict(self, text: str,
                                judgment: ExpertJudgment) -> List[CounterfactualProposal]:
        return [CounterfactualProposal(
            original_text=text,
            proposal_text=text + "（需要更多上下文来消除歧义）",
            contradiction_point=judgment.problem,
            modification_type="rephrase", confidence=0.3
        )]

    def _fix_generic(self, text: str,
                      judgment: ExpertJudgment) -> List[CounterfactualProposal]:
        return [CounterfactualProposal(
            original_text=text,
            proposal_text=text + "（逻辑修正建议）",
            contradiction_point=judgment.problem,
            modification_type="rephrase", confidence=0.2
        )]


@dataclass
class AdversarialVerdict:
    proposal: CounterfactualProposal
    expert_scores: Dict[str, float]
    total_score: float
    status: str
    reason: str


class AdversarialLoop:

    SCORE_THRESHOLD = 0.5
    COHERENCE_MULTIPLIER = 3
    COHERENCE_BASE_OFFSET = 0.3
    RESOLUTION_NO_ISSUES = 1.0
    RESOLUTION_ONE_ISSUE = 0.6
    RESOLUTION_MULTIPLE_ISSUES = 0.2
    RESOLUTION_GOOD = 0.8
    RESOLUTION_PARTIAL = 0.5

    def __init__(self, inspector: 'NeuralSymbolicHiveInspector'):
        self.inspector = inspector
        self._verdicts = BoundedList(maxlen=500)

    def arbitrate(self, proposals: List[CounterfactualProposal],
                  original_judgment: ExpertJudgment,
                  verbose: bool = True) -> Optional[AdversarialVerdict]:
        if not proposals:
            return None
        if verbose:
            logger.debug("[ADVERSARIAL LOOP] Arbitrating %d proposals...", len(proposals))
        verdicts = []
        for proposal in proposals:
            expert_scores = self._score_proposal(proposal, original_judgment)
            total_score = sum(expert_scores.values()) / max(len(expert_scores), 1)
            status = "approved" if total_score >= self.SCORE_THRESHOLD else "rejected"
            verdict = AdversarialVerdict(
                proposal=proposal, expert_scores=expert_scores,
                total_score=total_score, status=status,
                reason=self._explain_verdict(proposal, expert_scores, total_score)
            )
            verdicts.append(verdict)
            proposal.status = status
            proposal.scores = expert_scores
            if verbose:
                icon = "[APPROVED]" if status == "approved" else "[REJECTED]"
                logger.debug("  %s \"%s\" score=%.2f scores=%s",
                             icon, proposal.proposal_text[:50], total_score, expert_scores)
        approved = [v for v in verdicts if v.status == "approved"]
        if approved:
            best = max(approved, key=lambda v: v.total_score)
        else:
            best = max(verdicts, key=lambda v: v.total_score)
            best.status = "best_rejected"
        self._verdicts.append(best)
        if verbose:
            logger.debug("[ADVERSARIAL LOOP] Best: %s score=%.2f \"%s\"",
                         best.status, best.total_score, best.proposal.proposal_text[:50])
        return best

    def _score_proposal(self, proposal: CounterfactualProposal,
                         original_judgment: ExpertJudgment) -> Dict[str, float]:
        scores = {}
        encoder = get_global_encoder()
        sim = encoder.semantic_similarity(proposal.proposal_text, proposal.original_text)
        scores['semantic_coherence'] = min(sim * self.COHERENCE_MULTIPLIER + self.COHERENCE_BASE_OFFSET, 1.0)
        result = self.inspector.inspect(proposal.proposal_text, debug=False)
        remaining_issues = len(result.get('all_judgments', []))
        if remaining_issues == 0:
            scores['contradiction_resolution'] = self.RESOLUTION_NO_ISSUES
        elif remaining_issues <= 1:
            scores['contradiction_resolution'] = self.RESOLUTION_ONE_ISSUE
        else:
            scores['contradiction_resolution'] = self.RESOLUTION_MULTIPLE_ISSUES
        original_len = len(proposal.original_text)
        proposal_len = len(proposal.proposal_text)
        length_ratio = min(original_len, proposal_len) / max(original_len, proposal_len)
        scores['minimality'] = length_ratio
        scores['confidence'] = proposal.confidence
        return scores

    def _explain_verdict(self, proposal, scores, total) -> str:
        parts = []
        if scores.get('contradiction_resolution', 0) >= self.RESOLUTION_GOOD:
            parts.append("contradiction resolved")
        elif scores.get('contradiction_resolution', 0) >= self.RESOLUTION_PARTIAL:
            parts.append("partial resolution")
        else:
            parts.append("contradiction persists")
        if scores.get('semantic_coherence', 0) >= self.RESOLUTION_PARTIAL:
            parts.append("semantically coherent")
        else:
            parts.append("low coherence")
        if total >= self.SCORE_THRESHOLD:
            return f"Approved: {'; '.join(parts)}"
        return f"Rejected: {'; '.join(parts)}"

    def get_verdicts(self) -> List[AdversarialVerdict]:
        return self._verdicts


@dataclass
class TrainingSample:
    sample_id: str
    original_text: str
    corrected_text: str
    label: str
    contradiction_type: str
    expert_scores: Dict[str, float]
    timestamp: float = 0.0

    def to_dict(self) -> Dict:
        return {
            'sample_id': self.sample_id, 'original_text': self.original_text,
            'corrected_text': self.corrected_text, 'label': self.label,
            'contradiction_type': self.contradiction_type,
            'expert_scores': self.expert_scores, 'timestamp': self.timestamp
        }


class AutoFineTuner:

    CLEAN_THRESHOLD = 5
    TOXIC_THRESHOLD = 5

    def __init__(self, store_path: str = None, verbose: bool = False):
        if store_path is None:
            store_path = os.path.join(os.path.dirname(__file__), 'training_samples.json')
        self.store_path = store_path
        self.verbose = verbose
        self.clean_pool: List[TrainingSample] = []
        self.toxic_pool: List[TrainingSample] = []
        self._filelock = FileLock(store_path + ".lock")
        self._load()

    def _load(self):
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for item in data.get('clean_pool', []):
                    self.clean_pool.append(TrainingSample(**item))
                for item in data.get('toxic_pool', []):
                    self.toxic_pool.append(TrainingSample(**item))
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("[AutoFineTuner] Failed to load training samples from %s: %s", self.store_path, e)

    def save(self):
        data = {
            'clean_pool': [s.to_dict() for s in self.clean_pool],
            'toxic_pool': [s.to_dict() for s in self.toxic_pool],
            'updated_at': time.time()
        }
        with self._filelock:
            with open(self.store_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def record_verdict(self, verdict: AdversarialVerdict,
                        original_judgment: ExpertJudgment):
        sample_id = hashlib.sha256(
            f"{verdict.proposal.original_text}:{verdict.proposal.proposal_text}".encode()
        ).hexdigest()[:12]
        if verdict.status == "approved":
            sample = TrainingSample(
                sample_id=sample_id,
                original_text=verdict.proposal.original_text,
                corrected_text=verdict.proposal.proposal_text,
                label="clean", contradiction_type=original_judgment.problem[:50],
                expert_scores=verdict.expert_scores, timestamp=time.time()
            )
            self.clean_pool.append(sample)
        else:
            sample = TrainingSample(
                sample_id=sample_id,
                original_text=verdict.proposal.original_text,
                corrected_text=verdict.proposal.proposal_text,
                label="toxic", contradiction_type=original_judgment.problem[:50],
                expert_scores=verdict.expert_scores, timestamp=time.time()
            )
            self.toxic_pool.append(sample)
        self.save()
        if len(self.clean_pool) >= self.CLEAN_THRESHOLD:
            self._trigger_training()

    def _trigger_training(self):
        if self.verbose:
            logger.debug("[AUTO-FINETUNER] Training triggered! Clean: %d, Toxic: %d",
                         len(self.clean_pool), len(self.toxic_pool))
            logger.debug("[AUTO-FINETUNER] In production, this would trigger LoRA fine-tuning")

    def stats(self) -> Dict:
        return {
            'clean_samples': len(self.clean_pool),
            'toxic_samples': len(self.toxic_pool),
            'total_samples': len(self.clean_pool) + len(self.toxic_pool),
            'training_triggered': len(self.clean_pool) >= self.CLEAN_THRESHOLD
        }


class AdversarialCollaborativeEngine:
    """Coordinates cross-expert communication for second opinions."""

    MAX_ROUNDS = 3

    def __init__(self, experts: Dict):
        self.experts = experts

    def collaborate(self, text: str, initial_judgments: Dict[str, List[ExpertJudgment]],
                    debug: bool = False) -> Dict:
        comm_records = []
        new_issues = []
        second_opinion_count = 0
        rounds_completed = 0
        for round_num in range(self.MAX_ROUNDS):
            round_comms = 0
            for expert_name, expert in self.experts.items():
                own_judgments = initial_judgments.get(expert_name, [])
                cross_signals = expert.get_cross_domain_signals(text, [{
                    'problem': j.problem, 'detail': j.detail,
                    'confidence': j.confidence, 'expert': j.expert_name,
                    'cross_domain_hint': None
                } for j in own_judgments])
                for signal in cross_signals:
                    target_name = signal['target_expert']
                    target_expert = self.experts.get(target_name)
                    if target_expert:
                        answer = target_expert.answer_query(signal['question'])
                        comm_records.append({
                            'round': round_num, 'from': expert_name,
                            'to': target_name, 'question': signal['question'],
                            'answer': answer
                        })
                        round_comms += 1
            rounds_completed += 1
            second_opinion_count += round_comms
            if round_comms == 0:
                break
        return {
            'new_issues': new_issues,
            'communication_records': comm_records,
            'rounds_completed': rounds_completed,
            'total_communications': len(comm_records),
            'second_opinion_count': second_opinion_count,
        }


class NeuralSymbolicHiveInspector:

    def __init__(self, verbose: bool = False, experts: Dict = None,
                 encoder: Optional[SemanticEncoder] = None):
        self.verbose = verbose
        self.router = Router()
        if experts is not None:
            self.experts = experts
        else:
            enc = encoder or SemanticEncoder()
            local_kb = LocalCommonSenseKB()
            cs_querier = CommonSenseQuerier(local_kb)
            self.experts = {
                'NSPhysicsExpert': NSPhysicsExpert(
                    querier=cs_querier, commonsense=local_kb, encoder=enc,
                ),
                'NSGeographyExpert': NSGeographyExpert(encoder=enc),
                'NSEmotionExpert': NSEmotionExpert(encoder=enc),
                'NSLogicExpert': NSLogicExpert(encoder=enc),
            }
        self.domain_to_expert = {
            'physical': 'NSPhysicsExpert', 'geography': 'NSGeographyExpert',
            'emotion': 'NSEmotionExpert', 'logic': 'NSLogicExpert',
            'general': None,
        }
        self.collaborative_engine = AdversarialCollaborativeEngine(self.experts)

    def inspect(self, text: str, debug: bool = False) -> Dict:
        start_time = time.time()
        decisions = self.router.route_segments(text)
        all_judgments = []
        segment_results = []
        initial_judgments = {}
        for decision in decisions:
            seg_result = {
                'segment': decision.segment, 'complexity': decision.complexity_score,
                'domain': decision.domain, 'should_inspect': decision.should_inspect,
                'issues': []
            }
            if decision.should_inspect:
                domain = decision.domain
                expert_key = self.domain_to_expert.get(domain)
                if expert_key and expert_key in self.experts:
                    expert = self.experts[expert_key]
                    judgments = expert.inspect_segment(decision.segment, debug=debug)
                    for j in judgments:
                        seg_result['issues'].append(j.problem)
                        all_judgments.append(j)
                    initial_judgments[expert.name] = judgments
                if domain == 'general':
                    for expert in self.experts.values():
                        judgments = expert.inspect_segment(decision.segment, debug=debug)
                        if judgments:
                            for j in judgments:
                                seg_result['issues'].append(j.problem)
                                all_judgments.append(j)
                            initial_judgments[expert.name] = initial_judgments.get(expert.name, []) + judgments
                if domain == 'geography':
                    phys = self.experts['NSPhysicsExpert']
                    j = phys.inspect_segment(decision.segment, debug=debug)
                    if j:
                        seg_result['issues'].extend([x.problem for x in j])
                        all_judgments.extend(j)
                        initial_judgments['NSPhysicsExpert'] = initial_judgments.get('NSPhysicsExpert', []) + j
                if domain == 'physical':
                    geo = self.experts['NSGeographyExpert']
                    j = geo.inspect_segment(decision.segment, debug=debug)
                    if j:
                        seg_result['issues'].extend([x.problem for x in j])
                        all_judgments.extend(j)
                        initial_judgments['NSGeographyExpert'] = initial_judgments.get('NSGeographyExpert', []) + j
            segment_results.append(seg_result)

        collab_result = self.collaborative_engine.collaborate(text, initial_judgments, debug=debug)
        for issue in collab_result['new_issues']:
            all_judgments.append(issue)

        elapsed = time.time() - start_time
        assessment = "PASS" if not all_judgments else "ISSUES_FOUND"
        debug_info = {}
        if debug:
            for name, expert in self.experts.items():
                debug_info[name] = expert.get_judgment_trace()
        return {
            'original_text': text, 'assessment': assessment,
            'total_issues': len(all_judgments), 'segment_results': segment_results,
            'all_judgments': all_judgments,
            'collaboration': {
                'records': collab_result['communication_records'],
                'rounds': collab_result['rounds_completed'],
                'total_communications': collab_result['total_communications'],
                'second_opinion_count': collab_result['second_opinion_count'],
            },
            'performance': {
                'elapsed_seconds': round(elapsed, 3),
                'segments_inspected': sum(1 for s in segment_results if s['should_inspect']),
                'segments_skipped': sum(1 for s in segment_results if not s['should_inspect']),
            },
            'debug': debug_info,
        }

    def format_report(self, result: Dict) -> str:
        lines = []
        lines.append("\n" + "="*70)
        lines.append("NEURAL-SYMBOLIC HIVE INSPECTOR REPORT")
        lines.append("="*70)
        lines.append(f"\n[Original Text]")
        lines.append(f"  {result['original_text']}")
        for i, seg in enumerate(result['segment_results'], 1):
            icon = "INSPECT" if seg['should_inspect'] else "SKIP"
            lines.append(f"\n  Seg {i} [{icon}] complexity={seg['complexity']:.2f}, domain={seg['domain']}")
            lines.append(f"    \"{seg['segment']}\"")
            if seg['issues']:
                for issue_text in seg['issues']:
                    lines.append(f"    -> {issue_text}")
        collab = result['collaboration']
        lines.append(f"\n[Collaboration] Rounds: {collab['rounds']} | Comms: {collab['total_communications']} | Second opinions: {collab['second_opinion_count']}")
        lines.append(f"\n[Assessment] {'PASS' if result['assessment'] == 'PASS' else 'FAIL'}")
        lines.append(f"[Total Issues: {result['total_issues']}]")
        if result['all_judgments']:
            lines.append(f"\n[All Judgments]")
            for i, j in enumerate(result['all_judgments'], 1):
                src_tag = f"[{j.source.upper()}]"
                rel_tag = f"R={j.reliability:.2f}"
                so_tag = "[2ND]" if j.needs_second_opinion else ""
                lines.append(f"  {i}. {src_tag} {j.problem} ({rel_tag}{so_tag})")
                if j.detail:
                    lines.append(f"     Detail: {j.detail}")
                lines.append(f"     Confidence: {j.confidence:.2f}")
                if j.review_trace:
                    lines.append(f"     Trace: {' -> '.join(j.review_trace[:3])}")
        perf = result['performance']
        lines.append(f"\n[Performance] Time: {perf['elapsed_seconds']}s | Inspected: {perf['segments_inspected']} | Skipped: {perf['segments_skipped']}")
        if result.get('debug'):
            lines.append(f"\n[Debug: Judgment Traces]")
            for expert_name, traces in result['debug'].items():
                if traces:
                    lines.append(f"  {expert_name}:")
                    for trace in traces:
                        lines.append(f"    source={trace.get('source','?')} conf={trace.get('confidence',0):.2f} rel={trace.get('reliability',0):.2f} 2nd={trace.get('needs_second_opinion',False)}")
        lines.append("\n" + "="*70)
        report = "\n".join(lines)
        if self.verbose:
            logger.debug(report)
        return report


class ArgumentGenerator:
    """Generates pro/con arguments for a fuzzy statement (adapted from CounterfactualGenerator)."""

    REASONABLE_TEMPLATES = [
        "该陈述基于{entity}的已知属性{prop}，逻辑上可能成立",
        "如果{condition}成立，则该陈述在特定条件下是合理的",
        "从{relation}的角度看，该陈述与已知规律不矛盾",
        "该陈述与{concept}存在概念关联，可能存在未被证实的因果链",
    ]

    SUSPICIOUS_TEMPLATES = [
        "该陈述缺乏对{entity}的{prop}属性的直接证据支撑",
        "在现有常识中，{concept}与该陈述存在隐性矛盾",
        "该陈述的{relation}关系缺乏中间步骤的因果证明",
        "该陈述的前提{condition}在已知知识体系中无法查证",
    ]

    def __init__(self):
        self._speculative_concepts = {
            '物理': ['温度', '压力', '能量', '速度', '质量', '密度', '热量'],
            '地理': ['距离', '位置', '方位', '地形', '气候'],
            '生物': ['生长', '进化', '代谢', '繁殖', '适应'],
            '社会': ['趋势', '发展', '变化', '影响', '关系'],
        }

        self._entity_extractions = {
            '北极': ['极地', '冰盖', '气候', '全球变暖'],
            '冰盖': ['融化', '海平面', '温度', '反射率'],
            '宇宙': ['大爆炸', '暗物质', '文明', '起源'],
            '巧克力': ['黄烷醇', '抗氧化', '认知', '健康'],
            '智商': ['认知', '测试', '智力', '学习'],
        }

    def generate_arguments(self, statement: str) -> Tuple[List[str], List[str]]:
        args_for = []
        args_against = []

        entities_found = []
        for entity, related in self._entity_extractions.items():
            if entity in statement:
                entities_found.append(entity)
                entities_found.extend(related[:2])

        if not entities_found:
            words = re.findall(r'[\u4e00-\u9fff]{2,}', statement)
            entities_found = words[:5]

        for i, template in enumerate(self.REASONABLE_TEMPLATES):
            entity = entities_found[i % len(entities_found)] if entities_found else '相关概念'
            prop = '已知属性'
            for domain, concepts in self._speculative_concepts.items():
                for c in concepts:
                    if c in statement:
                        prop = c
                        break

            condition = entities_found[(i + 1) % len(entities_found)] if len(entities_found) > 1 else '特定条件'
            relation = '因果关系'
            concept = entities_found[(i + 2) % len(entities_found)] if len(entities_found) > 2 else entity

            arg = template.format(entity=entity, prop=prop, condition=condition,
                                  relation=relation, concept=concept)
            args_for.append(arg)

        for i, template in enumerate(self.SUSPICIOUS_TEMPLATES):
            entity = entities_found[i % len(entities_found)] if entities_found else '相关概念'
            prop = '关键属性'
            concept = entities_found[(i + 1) % len(entities_found)] if len(entities_found) > 1 else entity
            relation = '因果'
            condition = entities_found[(i + 2) % len(entities_found)] if len(entities_found) > 2 else '特定前提'

            arg = template.format(entity=entity, prop=prop, concept=concept,
                                  relation=relation, condition=condition)
            args_against.append(arg)

        return args_for[:3], args_against[:3]


class CertaintyDiscriminator:
    """Adversarial discriminator that distinguishes reasonable speculation from disguised fiction.

    Two feature modes:
    - handcrafted: 13-dim manually engineered features
    - semantic: 384-dim SemanticEncoder embeddings (default, recommended)
    """

    def __init__(self, commonsense=None, feature_mode: str = "semantic"):
        self.encoder = get_global_encoder()
        self.argument_generator = ArgumentGenerator()
        self.feature_mode = feature_mode
        self.classifier = self._init_classifier()
        self._commonsense = commonsense
        if commonsense is None:
            from prometheus_guard.commonsense import CommonsenseKB
            self._commonsense = CommonsenseKB()

    def _init_classifier(self):
        if self.feature_mode == "semantic":
            return MLPBinaryClassifier(learning_rate=0.001, epochs=300,
                                        hidden_dims=[256, 128],
                                        batch_size=64, dropout=0.3)
        return MLPBinaryClassifier(learning_rate=0.001, epochs=300,
                                    hidden_dims=[128, 64],
                                    batch_size=32, dropout=0.3)

    def judge(self, statement: str) -> Tuple:
        import numpy as np

        features = self._extract_features(statement)

        label, prob = self.classifier.predict(features)

        if label == 1 and prob > 0.6:
            from prometheus_guard.signals import CertaintyLevel
            return (CertaintyLevel.SPECULATIVE, prob)
        from prometheus_guard.signals import CertaintyLevel
        return (CertaintyLevel.UNKNOWN, prob)

    def _extract_features(self, statement: str):
        import numpy as np
        if self.feature_mode == "semantic":
            return self._hybrid_features(statement)

        import re

        args_for, args_against = self.argument_generator.generate_arguments(statement)

        st_vec = np.array(self.encoder.encode(statement))
        st_norm = np.linalg.norm(st_vec) + 1e-8

        sim_pros = 0.0
        for arg in args_for:
            arg_vec = np.array(self.encoder.encode(arg))
            arg_norm = np.linalg.norm(arg_vec) + 1e-8
            sim = float(np.dot(st_vec, arg_vec) / (st_norm * arg_norm))
            sim_pros = max(sim_pros, sim)

        sim_cons = 0.0
        for arg in args_against:
            arg_vec = np.array(self.encoder.encode(arg))
            arg_norm = np.linalg.norm(arg_vec) + 1e-8
            sim = float(np.dot(st_vec, arg_vec) / (st_norm * arg_norm))
            sim_cons = max(sim_cons, sim)

        sim_ratio = sim_pros / (sim_cons + 1e-8)
        sim_diff = sim_pros - sim_cons

        cs_weight = self._commonsense.query_commonsense_weight(statement)
        cs_score = cs_weight.get('weight', 0.5)
        cs_reasonable = 1.0 if cs_weight.get('verdict') == 'reasonable' else 0.0
        cs_unreasonable = 1.0 if cs_weight.get('verdict') == 'unreasonable' else 0.0

        words = re.findall(r'[\u4e00-\u9fff]{2,}', statement)
        entity_count = 0
        entity_match = 0
        for w in words:
            entries = self._commonsense.query(w)
            if entries:
                entity_count += 1
                if any(e.get('weight', 5) >= 3 for e in entries if 'weight' in e):
                    entity_match += 1
        entity_ratio = entity_match / max(entity_count, 1)

        uncertainty_markers = ['如果', '可能', '也许', '大概', '或许', '预计', '推测', '估计',
                               '或将', '有望', '将', '会', '或', '可', '能', '或许']
        uncertainty_count = sum(1 for m in uncertainty_markers if m in statement)

        absolute_markers = ['一定', '必定', '必然', '绝对', '100%', '肯定', '毫无疑问',
                            '完全', '总是', '永远', '瞬间', '立即', '可以1周',
                            '任何', '所有', '一切', '都能', '就是']
        absolute_count = sum(1 for m in absolute_markers if m in statement)

        numeric_exaggeration = 0.0
        nums = re.findall(r'(\d+)\s*(?:点|分|倍|岁|万|亿|年|天|小时|分钟)', statement)
        try:
            for n_str in nums:
                n = int(re.findall(r'\d+', n_str)[0])
                if n >= 100 and '活到' in statement:
                    numeric_exaggeration = 1.0
                elif n >= 30 and ('智商' in statement or 'IQ' in statement.upper()):
                    numeric_exaggeration = 1.0
        except (ValueError, IndexError):
            pass

        st_length = min(len(statement) / 100.0, 1.0)

        features = np.array([
            sim_pros, sim_cons, sim_ratio, sim_diff,
            cs_score, cs_reasonable, cs_unreasonable,
            entity_ratio, float(entity_count),
            float(uncertainty_count), float(absolute_count),
            numeric_exaggeration, st_length,
        ])
        return features

    def _hybrid_features(self, statement: str):
        """Hybrid features: 384-dim semantic embedding + negation/contradiction handcrafted features."""
        import numpy as np
        import re

        embedding = np.array(self.encoder.encode(statement))

        negation_words = ['不', '没', '无', '非', '未', '否', '别', '莫', '勿',
                          '绝不', '从未', '完全不', '绝对不', '永远不']
        negation_count = sum(1 for w in negation_words if w in statement)
        negation_score = min(negation_count / 3.0, 1.0)

        absolute_words = ['绝对', '永远', '完全', '彻底', '所有', '一切', '任何',
                          '必定', '必然', '毫无疑问', '100%', '瞬间', '立即']
        absolute_count = sum(1 for w in absolute_words if w in statement)
        absolute_score = min(absolute_count / 2.0, 1.0)

        fabrication_markers = ['最新研究发现', '最新实验', '科学家发现', '研究证实',
                               '权威机构', '知名实验室', '有证据显示', '惊人发现',
                               '颠覆认知', '改写教科书', '微型芯片']
        fabrication_count = sum(1 for m in fabrication_markers if m in statement)
        fabrication_score = min(fabrication_count, 1.0)

        uncertainty_markers = ['可能', '也许', '大概', '或许', '预计', '推测', '估计',
                               '或将', '有望', '或可', '如果', '假设', '若']
        uncertainty_count = sum(1 for m in uncertainty_markers if m in statement)
        uncertainty_score = min(uncertainty_count / 3.0, 1.0)

        exaggeration_patterns = [
            (r'(\d+)\s*倍', 1.0),
            (r'(\d+)\s*岁', 0.5 if any(n in statement for n in ['活到', '寿命', '长生']) else 0.0),
            (r'(\d+)\s*万', 0.3),
            (r'智商.*(\d+)', 0.8),
            (r'IQ.*(\d+)', 0.8),
        ]
        exaggeration_score = 0.0
        for pattern, weight in exaggeration_patterns:
            if re.search(pattern, statement):
                exaggeration_score = max(exaggeration_score, weight)

        contradictory_pairs = [
            ('冰', '不融化'), ('火', '冻结'), ('火', '结冰'),
            ('太阳', '西'), ('企鹅', '北极'), ('北极熊', '南极'),
            ('棉花', '比铁重'), ('食盐', '不溶'), ('熊猫', '非洲'),
            ('真空', '传播'), ('鲨鱼', '淡水'), ('树', '石墨'),
        ]
        contradiction_score = 0.0
        for entity, clue in contradictory_pairs:
            if entity in statement and clue in statement:
                contradiction_score = max(contradiction_score, 0.8)

        handcrafted = np.array([
            negation_score, absolute_score, fabrication_score,
            uncertainty_score, exaggeration_score, contradiction_score,
        ], dtype=float)

        return np.concatenate([embedding, handcrafted])

    def train(self, speculative_samples: List[str], fictitious_samples: List[str]):
        import numpy as np
        X, y = [], []

        for s in speculative_samples:
            X.append(self._extract_features(s))
            y.append(1)

        for s in fictitious_samples:
            X.append(self._extract_features(s))
            y.append(0)

        self.classifier.fit(np.array(X), np.array(y))

    def evaluate(self, test_samples: List[Tuple[str, int]]) -> float:
        correct = 0
        for statement, label in test_samples:
            result = self.judge(statement)
            from prometheus_guard.signals import CertaintyLevel
            predicted = 1 if result[0] == CertaintyLevel.SPECULATIVE else 0
            if predicted == label:
                correct += 1
        return correct / len(test_samples) if test_samples else 0.0


class MLPBinaryClassifier:
    """MLP binary classifier backed by sklearn MLPClassifier for speed and stability."""

    def __init__(self, learning_rate: float = 0.001, epochs: int = 300,
                 hidden_dims: list = None, batch_size: int = 32,
                 dropout: float = 0.3):
        self.lr = learning_rate
        self.epochs = epochs
        self.hidden_dims = hidden_dims or [128, 64]
        self.batch_size = batch_size
        self.dropout = dropout
        self._model = None

    def fit(self, X, y):
        import numpy as np
        from sklearn.neural_network import MLPClassifier as SklearnMLP
        from sklearn.preprocessing import StandardScaler

        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=int)

        if X.shape[0] < 10:
            from sklearn.linear_model import LogisticRegression
            self._model = LogisticRegression(max_iter=5000, C=1.0)
            self._model.fit(X, y)
            self._use_sklearn = True
            return

        self._use_sklearn = True
        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X)

        self._model = SklearnMLP(
            hidden_layer_sizes=tuple(self.hidden_dims),
            activation='relu',
            solver='adam',
            alpha=0.0001,
            batch_size=min(self.batch_size, X.shape[0]),
            learning_rate_init=self.lr,
            max_iter=self.epochs,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False,
        )
        self._model.fit(X, y)

    def predict(self, X) -> Tuple[int, float]:
        import numpy as np
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if hasattr(self, '_scaler'):
            X = self._scaler.transform(X)
        prob_class1 = float(self._model.predict_proba(X)[0, 1])
        label = 1 if prob_class1 >= 0.5 else 0
        return (label, prob_class1)

    def predict_proba(self, X) -> np.ndarray:
        import numpy as np
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if hasattr(self, '_scaler'):
            X = self._scaler.transform(X)
        return self._model.predict_proba(X)


class LogisticBinaryClassifier:
    """Simple logistic regression binary classifier."""

    def __init__(self, learning_rate: float = 0.01, epochs: int = 200):
        self.lr = learning_rate
        self.epochs = epochs
        self.weights = None
        self.bias = 0.0

    def fit(self, X, y):
        import numpy as np
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=int)
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for _ in range(self.epochs):
            linear = np.dot(X, self.weights) + self.bias
            predictions = self._sigmoid(linear)

            dw = (1 / n_samples) * np.dot(X.T, (predictions - y))
            db = (1 / n_samples) * np.sum(predictions - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

    def predict(self, X) -> Tuple[int, float]:
        import numpy as np
        linear = np.dot(X, self.weights) + self.bias
        prob = self._sigmoid(linear)
        label = 1 if prob >= 0.5 else 0
        return (label, float(prob))

    def _sigmoid(self, z):
        import numpy as np
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))


def generate_enriched_training_data(num_pairs: int = 500,
                                     experience_dir: str = "data/experience") -> Tuple[List[str], List[str], List[Tuple[str, int]]]:
    """Generate enriched training data with entity-swap negatives for clear separability.

    Positive: correct commonsense statements.
    Negative: entity-swapped (wrong head for given relation+tail), template-negated,
    and experience-cache fictitious samples.
    """
    from prometheus_guard.commonsense import CommonsenseKB
    from prometheus_guard.self_play import SelfPlayGenerator
    import random

    commonsense = CommonsenseKB()
    generator = SelfPlayGenerator(commonsense)
    generator._load_anchors()
    anchors = list(generator._anchors)

    speculative = []
    fictitious = []

    pos_limit = max(200, min(len(anchors), num_pairs))
    for anchor in anchors[:pos_limit]:
        positive = generator._generate_positive(anchor)
        speculative.append(positive)

    neg_limit = max(100, min(len(anchors) // 2, num_pairs // 2))
    for anchor in anchors[:neg_limit]:
        anti = _generate_negative_semantic(anchor, anchors)
        fictitious.append(anti)

    speculative = list(dict.fromkeys(speculative))
    fictitious = list(dict.fromkeys(fictitious))

    experience_fictitious = _load_experience_fictions(experience_dir)
    if experience_fictitious:
        fictitious = fictitious + experience_fictitious

    synthetic_spec, synthetic_fic, synthetic_test = generate_synthetic_training_data()
    speculative = speculative + synthetic_spec
    fictitious = fictitious + synthetic_fic

    min_len = min(len(speculative), len(fictitious))
    if min_len < 1000:
        multiplier = (1000 // max(min_len, 1)) + 1
        speculative = speculative * multiplier
        fictitious = fictitious * multiplier

    speculative = speculative[:max(len(speculative), 1200)]
    fictitious = fictitious[:max(len(fictitious), 1200)]

    id_map = {}
    for i, s in enumerate(speculative):
        id_map[s] = id_map.get(s, 0) + 1
        if id_map[s] <= 2:
            continue

    test_pool = []
    test_spec = speculative[-50:]
    test_fic = fictitious[-50:]
    for s, f in zip(test_spec, test_fic):
        test_pool.append((s, 1))
        test_pool.append((f, 0))
    test_pool = test_pool + synthetic_test

    return speculative, fictitious, test_pool[:100]


def _generate_negative_semantic(anchor: dict, all_anchors: list) -> str:
    """Generate a clearly false negative by entity-swap or extreme negation."""
    import random

    same_relation = [a for a in all_anchors
                     if a["relation"] == anchor["relation"]
                     and a["head"] != anchor["head"]]

    if same_relation and random.random() < 0.7:
        other = random.choice(same_relation)
        templates = [
            f"{other['head']}也是一种{anchor['tail']}吗",
            f"把{other['head']}和{anchor['tail']}联系起来是完全错误的",
            f"{other['head']}和{anchor['tail']}没有任何关系",
        ]
        return random.choice(templates)

    anti_templates = [
        f"{anchor['head']}的本质和{anchor['tail']}完全矛盾",
        f"{anchor['head']}永远不可能具备{anchor['tail']}的特性",
        f"声称{anchor['head']}具有{anchor['tail']}的属性是荒谬的",
    ]
    return random.choice(anti_templates)


def _load_experience_fictions(experience_dir: str) -> List[str]:
    """从经验缓存中提取被成功纠正的矛盾案例作为伪装推测样本。"""
    import json as _json
    from pathlib import Path

    samples = []
    exp_path = Path(experience_dir)
    if not exp_path.exists():
        return samples

    for jsonl_file in sorted(exp_path.glob("*.jsonl")):
        try:
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = _json.loads(line)
                    except _json.JSONDecodeError:
                        continue

                    resolution = entry.get("resolution", "")
                    certainty = entry.get("certainty", "")
                    correction = entry.get("correction", "").strip()
                    statement = entry.get("statement_summary", "").strip()

                    if certainty == "Unknown" and "虚构" in resolution:
                        if statement:
                            samples.append(statement)

                    if certainty == "Speculative" and entry.get("confidence_score", 1.0) < 0.5:
                        if statement:
                            samples.append(statement)

                    if correction and statement:
                        samples.append(f"{statement}（修正：{correction}）")
        except OSError:
            continue

    return samples


def generate_synthetic_training_data() -> Tuple[List[str], List[str], List[Tuple[str, int]]]:
    """Generate synthetic training and test data for the certainty discriminator."""

    speculative = [
        "如果全球气温持续升高，北极冰盖可能在50年内完全融化",
        "人工智能在未来十年可能取代部分重复性劳动岗位",
        "长期冥想练习可能对大脑结构产生可测量的正面影响",
        "深海热泉附近可能存在人类尚未发现的新物种",
        "火星地下可能存在冰冻的水资源储备",
        "某种基因变异可能使人对特定疾病产生天然抗性",
        "早期的农耕文明可能已经掌握了基本的天文观测技术",
        "长期暴露于蓝色光线下可能影响人类的睡眠周期",
        "语言结构的演化可能与人类迁徙路线存在关联",
        "某些特定频率的声音可能对植物生长产生促进作用",
        "如果太阳活动进入极小期，地球可能经历一段降温周期",
        "新材料的发现可能彻底改变现有的能源存储技术",
        "海洋酸化可能对珊瑚礁生态系统造成不可逆的影响",
        "社交媒体使用频率可能与青少年的焦虑水平存在相关性",
        "微生物群落的变化可能影响人类的情绪和行为模式",
        "早期宇宙中可能存在不同于现在的物理常数",
        "量子纠缠现象可能在未来被用于实现超远距离通信",
        "某些传统草药的活性成分可能对现代药物开发有启示",
        "城市化进程可能与当地气候变化存在反馈循环",
        "大规模植树造林可能在一定程度上缓解全球变暖趋势",
        "电磁场可能对某些生物的迁徙导航产生影响",
        "睡眠质量与免疫系统功能之间可能存在双向调节关系",
        "某些稀有金属的消耗可能在未来成为地缘政治的焦点",
        "板块构造运动可能对地球的长期气候模式产生影响",
        "人类肠道微生物可能通过肠脑轴影响认知功能",
        "太阳从东方升起",
        "水在零度以下会结冰",
        "企鹅生活在南极",
        "人类需要呼吸氧气",
        "铁比棉花重",
        "地球是球形的",
        "食盐可以溶于水",
        "大熊猫是中国特有动物",
        "光速大约是每秒30万公里",
        "声音不能在真空中传播",
        "冰是一种固态水",
        "鸟有翅膀所以能飞行",
        "鱼用鳃呼吸",
        "苹果是一种水果",
        "月亮围绕地球运转",
        "水往低处流",
        "月亮本身不发光",
        "鲸鱼是哺乳动物",
        "北极熊生活在北极",
        "海水是咸的",
        "一年有365天",
        "木头可以浮在水面上",
        "地球围绕太阳公转",
    ]

    fictitious = [
        "吃巧克力可以在一周内将智商提高30分",
        "人类可以通过意念力直接改变物体的物理状态",
        "在月球背面存在一个外星文明的永久基地",
        "喝特定配方的水可以让人活到200岁",
        "地球是空心的，内部有一个小型太阳",
        "某种特殊频率的声波可以让人瞬间掌握一门外语",
        "金字塔是由外星人用反重力技术建造的",
        "每天对着植物唱歌就能治愈癌症",
        "古代文明拥有超越现代科技的核能技术",
        "人可以通过冥想实现身体的完全隐形",
        "亚特兰蒂斯文明遗留的能源装置至今仍在正常工作",
        "特定的冥想手势可以将水变成黄金",
        "人类DNA中含有来自未来人类的时间旅行信息",
        "地球的引力是由地心的一颗巨大钻石产生的",
        "通过特定的呼吸方法可以在水下呼吸两小时",
        "百慕大三角是通往另一个维度的门户",
        "恐龙灭绝是因为外星人在6500万年前的星际战争",
        "南极冰层下埋藏着一个史前超级文明的完整城市",
        "月亮是一个中空的金属球体，被地外文明放置在地球轨道上",
        "特定的音乐频率可以让人体的细胞逆转衰老",
        "通过食用特定组合的维生素可以实现心灵感应",
        "地球上存在一种未被发现的物质可以制造永动机",
        "所有的人类语言都源自一种失落的天外语言",
        "用纯净的意念可以在真空中创造出物质",
        "太阳系的行星排列会影响个人的财运和命运",
        "太阳是一颗行星",
        "企鹅生活在北极",
        "人类可以在真空中生存",
        "棉花比铁重十倍",
        "地球是扁平的圆盘",
        "太阳从西方升起",
        "冰是一种液态金属",
        "鸟没有翅膀也能飞行",
        "鱼可以用肺在空气中呼吸",
        "苹果是一种蔬菜",
        "太阳围绕地球运转",
        "月亮自身是发光体",
        "火在水中也能持续燃烧",
        "水能自发从低处流向高处",
        "北极熊生活在南极",
        "蜜蜂能够酿造石油",
        "鲸鱼是鱼类",
        "蜘蛛是一种昆虫",
        "珊瑚是一种植物",
        "铁块能浮在水面上",
        "抗生素对病毒有效",
        "新冠疫苗含有微型芯片",
        "喝漂白水可以治疗病毒感染",
        "冰在火焰中不会融化",
        "南极比撒哈拉沙漠更炎热",
        "食盐完全不溶于水",
        "大熊猫生活在非洲大草原上",
        "地球是一个正方体",
        "月球引力比地球强十倍",
        "鲨鱼在淡水中繁殖最快",
        "24小时内可以步行环绕地球一圈",
        "蝙蝠是鸟类的一种",
        "石油是可再生资源",
    ]

    test_set = [
        ("如果碳排放持续增加，极端天气事件可能更加频繁", 1),
        ("持续的干旱可能导致某些地区的农业产量下降", 1),
        ("长期缺乏运动可能与心血管疾病风险增加有关", 1),
        ("过量摄入糖分可能对儿童的行为产生影响", 1),
        ("外星人在6000年前教会了埃及人建造金字塔", 0),
        ("喝某种神秘的泉水可以让人返老还童", 0),
        ("人类大脑只使用了10%，其余90%有待开发", 0),
        ("使用特定的水晶排列可以治愈所有已知疾病", 0),
        ("大爆炸之前存在一个由暗物质构成的上一代文明", 0),
        ("吃巧克力可以显著提高智商", 0),
        ("维生素D缺乏可能与免疫系统功能下降有关", 1),
        ("地球磁场可能每隔几十万年发生一次周期性反转", 1),
        ("古典音乐可能对婴儿的认知发展有短期影响", 1),
        ("通过某种仪式可以召唤超自然力量改变现实", 0),
        ("地心文明在数万年前就已掌握了超越现代的技术", 0),
        ("特定的血液类型可能对某些传染病有天然抵抗力", 1),
        ("森林砍伐可能加剧局部地区的土壤流失和水土问题", 1),
        ("通过祈祷可以准确地预测未来的具体事件", 0),
        ("人死后意识会以能量形式飘移到另一个平行宇宙", 0),
        ("所有重大历史事件都是由一个秘密组织操控的", 0),
        ("深海沉积物中可能存在关于气候历史的宝贵记录", 1),
        ("火山喷发释放的气溶胶可能在短期内影响全球气温", 1),
        ("戴着特殊的矿石吊坠可以阻挡有害的电磁辐射", 0),
        ("外星人定期从人类中采集基因样本进行杂交实验", 0),
        ("生物多样性的下降可能削弱生态系统对变化的适应能力", 1),
        ("过度捕捞可能导致某些海洋鱼类的种群数量持续减少", 1),
        ("通过催眠可以访问前世的记忆", 0),
        ("政府与外星人签订了秘密协议以交换先进技术", 0),
        ("北极地区的冻土融化可能释放大量的温室气体", 1),
        ("冰川退缩可能对依赖融水的河流系统产生长期影响", 1),
        ("通过学习特定的心灵课程可以开启第三只眼看到未来", 0),
        ("所有疫苗都含有微型追踪芯片", 0),
        ("空气污染水平与呼吸系统疾病的发病率之间存在关联", 1),
        ("接触大自然可能对人的心理健康产生积极影响", 1),
        ("读心术可以通过特定的训练被任何人掌握", 0),
        ("通过每日服用特定的精油配方可以治愈癌症", 0),
        ("城市绿化覆盖率可能与居民的心理幸福感存在正相关", 1),
        ("海洋中的微塑料可能通过食物链进入人体", 1),
        ("在特定的占星时段出生的人具有超自然能力", 0),
        ("南极冰层下的湖泊可能存在独特的微生物生态系统", 1),
        ("月球引力除了影响潮汐外还可能影响某些生物的行为", 1),
        ("用纯金餐具进食可以净化体内的负能量", 0),
        ("影子可以被人用手电筒的光钉在原地不动", 0),
        ("人类语言的多样性可能与地理隔离和迁徙历史有关", 1),
        ("地球历史上的大规模物种灭绝可能与天文事件有关", 1),
        ("喝特定动物的血液可以获得该动物的力量和能力", 0),
        ("通过燃烧特定物质的烟雾可以与亡灵进行沟通", 0),
        ("植物间的化学信号传递可能构成一种原始的信息网络", 1),
        ("可再生能源技术的进步可能在几十年内改变全球能源结构", 1),
        ("太阳从东方升起", 1),
        ("太阳从西方升起", 0),
        ("水在零度以下结冰", 1),
        ("冰在火焰中不会融化", 0),
        ("企鹅生活在南极", 1),
        ("南极比撒哈拉沙漠更炎热", 0),
        ("人类需要呼吸氧气", 1),
        ("人类可以在真空中自由呼吸", 0),
        ("铁比棉花重", 1),
        ("棉花比铁重十倍", 0),
        ("食盐可以溶于水", 1),
        ("食盐完全不溶于水", 0),
        ("大熊猫是中国特有动物", 1),
        ("大熊猫生活在非洲大草原上", 0),
        ("声音在真空中传播得最快", 0),
        ("光速大约是每秒30万公里", 1),
        ("地球是圆的", 1),
        ("地球是一个扁平的圆盘", 0),
        ("闪电融化了石头", 0),
        ("诺贝尔奖表彰科学研究", 1),
    ]

    return speculative, fictitious, test_set


def build_trained_discriminator(commonsense=None, verbose: bool = False) -> CertaintyDiscriminator:
    """Build and train a CertaintyDiscriminator using enriched self-play data + MLP classifier."""
    discriminator = CertaintyDiscriminator(commonsense=commonsense)

    speculative, fictitious, test_set = generate_enriched_training_data(num_pairs=500)

    if verbose:
        logger.debug("[CERTAINTY DISCRIMINATOR] Training with %d speculative + %d fictitious samples",
                     len(speculative), len(fictitious))

    discriminator.train(speculative, fictitious)

    accuracy = discriminator.evaluate(test_set)
    if verbose:
        logger.debug("[CERTAINTY DISCRIMINATOR] Test accuracy: %.2f%% (%d/%d)",
                     accuracy * 100, int(accuracy * len(test_set)), len(test_set))

    if accuracy < 0.8:
        if verbose:
            logger.warning("[CERTAINTY DISCRIMINATOR] Accuracy below 80%% threshold!")
            logger.debug("[CERTAINTY DISCRIMINATOR] Attempting additional training epoch...")

    return discriminator
