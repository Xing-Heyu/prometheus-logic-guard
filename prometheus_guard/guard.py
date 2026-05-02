"""
Prometheus LogicGuard - 对外唯一入口

用法:
    from prometheus_guard import LogicGuard

    guard = LogicGuard()
    result = guard.inspect("他用手电筒的光把影子钉在原地")
    result.verdict       # "contradiction"
    result.confidence    # 0.99
"""

import json
import os
import sys
import time
import uuid
from typing import Optional, Union, List, Dict

from dataclasses import asdict
from prometheus_guard.logger import get_logger
from prometheus_guard.schemas import InspectionResult, Contradiction, Correction, InterceptSignal
from prometheus_guard.encoder import SemanticEncoder, get_global_encoder, release_global_encoder
from prometheus_guard.router import MetaCognitiveRouter, TaskDistribution
from prometheus_guard.commonsense import CommonsenseKB, LocalCommonSenseKB, CommonSenseQuerier
from prometheus_guard.memory import (
    ExperienceLogger, ExperienceMemory, IntuitionChannel, LifelongLearner,
    SystemIdentity, ExperienceWriter, ExperienceIndexer,
    ExperienceRetriever, ExperienceCleaner
)
from prometheus_guard.adversarial import (
    CounterfactualGenerator, AdversarialLoop, AutoFineTuner,
    NeuralSymbolicHiveInspector, build_trained_discriminator
)
from prometheus_guard.certainty import ContextExtractor, CertaintyGrader
from prometheus_guard.reflection import ReflectionLoop
from prometheus_guard.evolution import EvolutionLoop
from prometheus_guard.self_play import SelfPlayGenerator
from prometheus_guard.signals import (
    LogicFingerprintExtractor, EvolvingRuleStore, CorrectionSignalGenerator,
    CertaintyLevel
)
from prometheus_guard.experts.base import ExpertJudgment
from prometheus_guard.experts.physics import NSPhysicsExpert
from prometheus_guard.experts.geography import NSGeographyExpert
from prometheus_guard.experts.emotion import NSEmotionExpert
from prometheus_guard.experts.logic import NSLogicExpert
from prometheus_guard.experts.medical import NSMedicalExpert
from prometheus_guard.experts.legal import NSLegalExpert
from prometheus_guard.experts.financial import NSFinancialExpert
from prometheus_guard.router import ParallelConsultationEngine, ArbitrationResult

logger = get_logger("prometheus_guard.guard")


def _get_package_version():
    from prometheus_guard import __version__
    return __version__

MIN_INTERCEPT_TEXT_LENGTH = 4
DEFAULT_MEMORY_DIR_PREFIX = ".prometheus"
DEFAULT_LEARNED_RULES_FILENAME = "learned_rules.json"
DEFAULT_TRAINING_SAMPLES_FILENAME = "training_samples.json"
DEFAULT_EXPERIENCE_MEMORY_FILENAME = "experience_memory.json"
DEFAULT_EM_STORAGE_DIR = "data/experience"


class LogicGuard:
    """Prometheus LogicGuard - 可插拔的逻辑质控插件"""

    def __init__(self, config_path: Optional[str] = None,
                 memory_dir: Optional[str] = None,
                 verbose: bool = False):
        self._closed = False
        self.config_path = config_path
        self.verbose = verbose
        from prometheus_guard.logger import configure_logging
        configure_logging(verbose=verbose)
        self.instance_id = str(uuid.uuid4())[:8]
        base_dir = memory_dir or os.path.join(os.path.expanduser("~"), DEFAULT_MEMORY_DIR_PREFIX, self.instance_id)
        os.makedirs(base_dir, exist_ok=True)

        self.encoder = get_global_encoder()
        self.meta_router = MetaCognitiveRouter()
        self._local_cs_kb = LocalCommonSenseKB()
        self._cs_querier = CommonSenseQuerier(self._local_cs_kb)
        self.commonsense_kb = CommonsenseKB()

        self.experts = {
            'NSPhysicsExpert': NSPhysicsExpert(
                querier=self._cs_querier,
                commonsense=self._local_cs_kb,
                encoder=self.encoder,
            ),
            'NSGeographyExpert': NSGeographyExpert(encoder=self.encoder),
            'NSEmotionExpert': NSEmotionExpert(encoder=self.encoder),
            'NSLogicExpert': NSLogicExpert(encoder=self.encoder),
            'NSMedicalExpert': NSMedicalExpert(encoder=self.encoder),
            'NSLegalExpert': NSLegalExpert(encoder=self.encoder),
            'NSFinancialExpert': NSFinancialExpert(encoder=self.encoder),
        }

        self.consultation_engine = ParallelConsultationEngine(
            self.experts, self.commonsense_kb
        )
        self.proposal_generator = CounterfactualGenerator()
        self.adversarial_loop = AdversarialLoop(
            NeuralSymbolicHiveInspector(experts=self.experts, encoder=self.encoder)
        )
        self.fingerprint_extractor = LogicFingerprintExtractor()
        self.rule_store = EvolvingRuleStore(
            os.path.join(base_dir, DEFAULT_LEARNED_RULES_FILENAME)
        )
        self.auto_finetuner = AutoFineTuner(
            os.path.join(base_dir, DEFAULT_TRAINING_SAMPLES_FILENAME),
            verbose=self.verbose
        )
        self.experience_logger = ExperienceLogger(self.encoder)
        self.experience_memory = ExperienceMemory(
            self.encoder,
            os.path.join(base_dir, DEFAULT_EXPERIENCE_MEMORY_FILENAME),
            verbose=self.verbose
        )
        self.intuition_channel = IntuitionChannel(
            self.experience_memory, self.encoder
        )

        self.context_extractor = ContextExtractor()
        self.certainty_discriminator = build_trained_discriminator(
            commonsense=self.commonsense_kb
        )
        self.reflection_loop = ReflectionLoop(self.encoder, self.commonsense_kb)
        self.certainty_grader = CertaintyGrader(
            commonsense_kb=self.commonsense_kb,
            context_extractor=self.context_extractor,
            encoder=self.encoder,
            discriminator=self.certainty_discriminator,
            reflection_loop=self.reflection_loop
        )

        self.self_play_generator = SelfPlayGenerator(self.commonsense_kb)
        self.evolution_loop = EvolutionLoop(
            base_model=None,
            experience_memory=self.experience_memory,
            sample_curator=self.auto_finetuner
        )
        self.system_identity = SystemIdentity(version=_get_package_version())

        em_config = self._load_em_config()
        storage_dir = em_config.get("storage_dir", DEFAULT_EM_STORAGE_DIR)
        self.em_indexer = ExperienceIndexer(storage_dir)
        self.em_writer = ExperienceWriter(storage_dir)
        self.em_retriever = ExperienceRetriever(self.em_indexer)
        self.em_cleaner = ExperienceCleaner(storage_dir)
        self.em_indexer.rebuild_on_startup()

    def inspect(self, text: str, context: str = "") -> InspectionResult:
        """文本质控入口

        对给定文本执行完整的逻辑质控流水线：
        直觉通道 -> 确定性分级 -> 元认知路由 -> 并行专家会诊 -> 对抗修正

        Args:
            text: 需要被质控的目标文本
            context: 可选的上下文信息

        Returns:
            InspectionResult 对象，包含 verdict, confidence, contradictions, corrections 等字段
        """
        start_time = time.time()

        intuition = self.intuition_channel.check_intuition(text, verbose=self.verbose)
        if intuition.mode == "intuition":
            elapsed = time.time() - start_time
            corrections = [Correction(
                original=text,
                corrected=intuition.suggested_correction or "",
                score=intuition.similarity,
                method='intuition'
            )] if intuition.suggested_correction else []

            intuition_contradictions = []
            if intuition.matched_experience:
                intuition_contradictions.append(Contradiction(
                    description=f"Intuition: similar to known contradiction '{intuition.matched_experience.original_text}'",
                    domain="intuition",
                    confidence=intuition.similarity,
                    expert="IntuitionChannel",
                    evidence=[intuition.matched_experience.original_text]
                ))

            certainty_info = self.certainty_grader.grade(text, [], [])
            result = InspectionResult(
                text=text,
                verdict="contradiction",
                confidence=intuition.similarity,
                contradictions=intuition_contradictions,
                corrections=corrections,
                mode="intuition",
                categories={"certainty": certainty_info["level"].value, "certainty_score": certainty_info["score"]},
                certainty=certainty_info["level"].value,
                certainty_score=certainty_info["score"],
                evidence=certainty_info.get("evidence", []),
                missing_evidence=certainty_info.get("missing_evidence", ""),
                recommendation=certainty_info.get("recommendation", ""),
                elapsed=round(elapsed, 3),
            )
            int_entities, int_relations = self._extract_entities_relations(text)
            self._maybe_store_experience(result, text, int_entities, int_relations)
            return result

        if self.verbose:
            logger.debug("[MODE] DEEP REASONING")

        entities, relations = self._extract_entities_relations(text)
        context_constraints = self.context_extractor.extract(text)

        certainty_results = self.certainty_grader.grade(text, entities, relations)

        self.system_identity.record_check(
            certainty_results["level"].value,
            domain="general"
        )

        if certainty_results["level"] == CertaintyLevel.UNKNOWN:
            elapsed = time.time() - start_time
            if self.verbose:
                logger.debug("[CERTAINTY] UNKNOWN - 模型不具备回答该问题的知识基础")
                logger.debug("缺失证据: %s", certainty_results.get('missing_evidence', ''))
            result = InspectionResult(
                text=text,
                verdict="unknown",
                confidence=0.0,
                contradictions=[],
                corrections=[],
                mode="epistemic_boundary",
                categories={
                    "certainty": certainty_results["level"].value,
                    "certainty_score": certainty_results["score"],
                    "missing_evidence": certainty_results.get("missing_evidence", "")
                },
                certainty=certainty_results["level"].value,
                certainty_score=certainty_results["score"],
                evidence=certainty_results.get("evidence", []),
                missing_evidence=certainty_results.get("missing_evidence", ""),
                recommendation=certainty_results.get("recommendation", ""),
                elapsed=round(elapsed, 3),
            )
            self._maybe_store_experience(result, text, entities, relations)
            return result

        dispatch = self.meta_router.route_and_dispatch(
            text, top_k=3, min_score=0.05, verbose=self.verbose
        )

        if not dispatch.activated_experts:
            elapsed = time.time() - start_time
            if self.verbose:
                logger.debug("[RESULT] No experts activated")
            result = InspectionResult(
                text=text, verdict="safe", confidence=1.0,
                mode="deep_reasoning",
                categories={
                    "certainty": certainty_results["level"].value,
                    "certainty_score": certainty_results["score"]
                },
                certainty=certainty_results["level"].value,
                certainty_score=certainty_results["score"],
                evidence=certainty_results.get("evidence", []),
                missing_evidence=certainty_results.get("missing_evidence", ""),
                recommendation=certainty_results.get("recommendation", ""),
                elapsed=round(elapsed, 3)
            )
            self._maybe_store_experience(result, text, entities, relations)
            return result

        arbitration = self.consultation_engine.parallel_consult(
            text, dispatch.dispatch_plan, verbose=self.verbose
        )

        corrections = []
        if arbitration.final_verdict in ("confirmed_contradiction", "possible_issue"):
            all_judgments = []
            for cr in arbitration.consultation_results:
                all_judgments.extend(cr.judgments)

            if all_judgments:
                best_judgment = max(all_judgments, key=lambda j: j.confidence)
                proposals = self.proposal_generator.generate_counterfactual(
                    text, best_judgment, num_proposals=3
                )

                if proposals:
                    verdict = self.adversarial_loop.arbitrate(
                        proposals, best_judgment, verbose=self.verbose
                    )
                    if verdict and verdict.status == "approved":
                        corrections.append(Correction(
                            original=text,
                            corrected=verdict.proposal.proposal_text,
                            score=verdict.total_score,
                            method='deep_reasoning'
                        ))
                        self.auto_finetuner.record_verdict(verdict, best_judgment)

                fp = self.fingerprint_extractor.extract(best_judgment, text)
                self.rule_store.add_fingerprint(fp)

        if corrections:
            entry = self.experience_logger.log_successful_correction(
                original_text=text,
                dispatch=dispatch,
                corrected_text=corrections[0].corrected,
                fingerprint="",
                contradiction_type="logic_check",
                confidence=arbitration.confidence,
                correction_score=corrections[0].score
            )
            self.experience_memory.store(entry)

        elapsed = time.time() - start_time

        contradictions = self._extract_contradictions(arbitration)
        verdict = self._translate_verdict(arbitration.final_verdict)

        categories = dict(dispatch.category_scores)
        categories["certainty"] = certainty_results["level"].value
        categories["certainty_score"] = certainty_results["score"]

        result = InspectionResult(
            text=text,
            verdict=verdict,
            confidence=arbitration.confidence,
            contradictions=contradictions,
            corrections=corrections,
            mode="deep_reasoning",
            categories=categories,
            certainty=certainty_results["level"].value,
            certainty_score=certainty_results["score"],
            evidence=certainty_results.get("evidence", []),
            missing_evidence=certainty_results.get("missing_evidence", ""),
            recommendation=certainty_results.get("recommendation", ""),
            elapsed=round(elapsed, 3),
        )
        self._maybe_store_experience(result, text, entities, relations)
        return result

    def intercept(self, token: str, context: str = "") -> InterceptSignal:
        full_text = context + token if context else token
        if len(full_text) < MIN_INTERCEPT_TEXT_LENGTH:
            return InterceptSignal(signal_type="safe", confidence=0.0,
                                    message="Text too short for analysis")

        result = self.inspect(full_text)
        if result.verdict == "contradiction":
            suggested = result.corrections[0].corrected if result.corrections else None
            return InterceptSignal(signal_type="interrupt", confidence=result.confidence,
                                    message="Logical contradiction detected",
                                    suggested_fix=suggested)
        elif result.verdict == "possible_issue":
            return InterceptSignal(signal_type="warning", confidence=result.confidence,
                                    message="Possible logical issue detected")
        return InterceptSignal(signal_type="safe", confidence=1.0 - result.confidence,
                                message="No issues detected")

    def get_growth_report(self) -> dict:
        report = self.system_identity.get_growth_report()
        report["experience_cache"] = self.em_cleaner.get_stats()
        return report

    def trigger_evolution(self) -> dict:
        return self.evolution_loop.check_and_evolve()

    def generate_self_play_data(self, num_pairs: int = 500) -> list:
        return self.self_play_generator.generate_training_pairs(num_pairs)

    def _extract_contradictions(self, arbitration) -> list:
        contradictions = []
        for cr in arbitration.consultation_results:
            for j in cr.judgments:
                try:
                    contradictions.append(Contradiction(
                        description=getattr(j, 'detail', str(getattr(j, 'problem', '未知问题'))),
                        domain=getattr(j, 'domain', getattr(cr, 'category', '未分类')),
                        confidence=getattr(j, 'confidence', 0.0),
                        expert=getattr(cr, 'expert_name', 'unknown'),
                        evidence=getattr(j, 'review_trace', [])
                    ))
                except Exception:
                    logger.warning("[LogicGuard] Failed to extract contradiction from judgment: %s", 
                                   getattr(j, 'problem', 'unknown'), exc_info=True)
                    continue
        return contradictions

    def _translate_verdict(self, raw: str) -> str:
        mapping = {
            'confirmed_contradiction': 'contradiction',
            'possible_issue': 'possible_issue',
            'ambiguous': 'ambiguous',
            'no_issue': 'safe',
            'safe': 'safe',
        }
        return mapping.get(raw, raw)

    _entities_cache = None
    _relations_cache = None
    _spacy_nlp = None

    @classmethod
    def _load_entities(cls) -> list:
        if cls._entities_cache is not None:
            return cls._entities_cache
        try:
            entities_path = os.path.join(os.path.dirname(__file__), 'data', 'entities.json')
            with open(entities_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            cls._entities_cache = data.get('entities', [])
        except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load entities from %s: %s", entities_path, e)
            cls._entities_cache = []
        return cls._entities_cache

    @classmethod
    def _load_relations(cls) -> list:
        if cls._relations_cache is not None:
            return cls._relations_cache
        try:
            relations_path = os.path.join(os.path.dirname(__file__), 'data', 'relations.json')
            with open(relations_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            cls._relations_cache = data.get('relations', [])
        except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
            logger.warning("Failed to load relations from %s: %s", relations_path, e)
            cls._relations_cache = []
        return cls._relations_cache

    def _extract_entities_relations(self, text: str):
        entities = []
        relations = []

        known_entities = self._load_entities()
        for entity in known_entities:
            if entity in text:
                entities.append(entity)

        if not entities:
            spacy_entities = self._try_spacy_ner(text)
            if spacy_entities:
                entities = spacy_entities

        known_relations = self._load_relations()
        for rel in known_relations:
            if rel in text:
                relations.append(rel)

        return entities, relations

    def _try_spacy_ner(self, text: str) -> list:
        if self._spacy_nlp is None:
            try:
                import spacy
                self._spacy_nlp = spacy.load('zh_core_web_sm')
            except (ImportError, OSError) as e:
                logger.debug("zh_core_web_sm not available: %s", e)
                try:
                    import spacy
                    self._spacy_nlp = spacy.load('en_core_web_sm')
                except (ImportError, OSError) as e:
                    logger.debug("en_core_web_sm not available: %s", e)
                    return []
        try:
            doc = self._spacy_nlp(text)
            return [ent.text for ent in doc.ents]
        except (RuntimeError, ValueError) as e:
            logger.warning("spaCy NER failed: %s", e)
            return []

    def _load_em_config(self) -> dict:
        from prometheus_guard.config import load_config
        try:
            config = load_config(self.config_path if hasattr(self, 'config_path') else None)
            return config.get("experience_memory", {})
        except FileNotFoundError as e:
            logger.warning("Experience memory config file not found: %s", e)
            return {}
        except Exception as e:
            logger.error("Failed to load experience memory config: %s", e)
            return {}

    def _maybe_store_experience(self, result: InspectionResult, text: str,
                                 entities: list, relations: list):
        result_dict = asdict(result)
        if self.em_writer.should_write(result_dict):
            exp_id, entry = self.em_writer.write(result_dict, text, entities, relations)
            if exp_id and entry:
                self.em_indexer.add_to_index(entry)
                self.em_cleaner.check_and_clean()

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.rule_store.save()
        except Exception:
            logger.exception("[LogicGuard] Failed to save rule store on close")
        try:
            self.experience_memory._save()
        except Exception:
            logger.exception("[LogicGuard] Failed to save experience memory on close")
        try:
            self.em_indexer._save_index_files()
        except Exception:
            logger.exception("[LogicGuard] Failed to save index files on close")
        release_global_encoder()
        logger.debug("[LogicGuard] Resources released")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def main():
    """CLI entry point for prometheus-guard."""
    import argparse
    
    parser = argparse.ArgumentParser(
        prog='prometheus-guard',
        description='Prometheus LogicGuard - Logic quality control plugin for text generation'
    )
    parser.add_argument(
        'text', 
        nargs='?', 
        help='Text to inspect for logical contradictions'
    )
    parser.add_argument(
        '--verbose', '-v', 
        action='store_true', 
        help='Enable verbose output with debug information'
    )
    parser.add_argument(
        '--version', 
        action='version', 
        version=f'%(prog)s {_get_package_version()}'
    )
    parser.add_argument(
        '--output', '-o',
        choices=['json', 'text'],
        default='json',
        help='Output format (default: json)'
    )
    
    args = parser.parse_args()
    
    if not args.text:
        parser.print_help()
        return 0
    
    try:
        with LogicGuard(verbose=args.verbose) as guard:
            result = guard.inspect(args.text)

            if args.output == 'json':
                output = json.dumps(asdict(result), ensure_ascii=False, indent=2)
                sys.stdout.write(output + '\n')
            else:
                lines = [
                    f"\n{'='*60}",
                    f"Text: {result.text}",
                    f"Verdict: {result.verdict}",
                    f"Confidence: {result.confidence:.2%}",
                    f"Mode: {result.mode}",
                    f"Elapsed: {result.elapsed}s",
                ]
                if result.contradictions:
                    lines.append(f"\nContradictions found: {len(result.contradictions)}")
                    for i, c in enumerate(result.contradictions, 1):
                        lines.append(f"  {i}. [{c.domain}] {c.description} (confidence: {c.confidence:.2%})")
                if result.corrections:
                    lines.append(f"\nSuggested corrections:")
                    for i, c in enumerate(result.corrections, 1):
                        lines.append(f"  {i}. {c.corrected} (score: {c.score:.2f})")
                lines.append(f"{'='*60}\n")
                sys.stdout.write('\n'.join(lines) + '\n')

            return 0 if result.verdict != 'contradiction' else 1

    except Exception as e:
        logger.error("Error: %s", e, exc_info=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
