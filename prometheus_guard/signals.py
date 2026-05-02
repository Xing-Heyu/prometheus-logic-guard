"""
signals.py - Prometheus LogicGuard
Signal types and engine infrastructure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Callable
import hashlib
import json
import os
import queue
import threading
import time

from filelock import FileLock
from prometheus_guard.adversarial import NeuralSymbolicHiveInspector
from prometheus_guard.encoder import get_global_encoder
from prometheus_guard.logger import get_logger
from prometheus_guard.router import Router
from prometheus_guard.schemas import BoundedList

logger = get_logger("prometheus_guard.signals")


class SignalType(Enum):

    WARNING = "WARNING"

    INTERRUPT = "INTERRUPT"

    FEEDBACK = "FEEDBACK"


class CertaintyLevel(Enum):
    VERIFIED = "Verified"
    SPECULATIVE = "Speculative"
    UNKNOWN = "Unknown"





@dataclass
class EngineSignal:
    """引擎间通信信号"""
    signal_type: SignalType
    source: str
    target: str
    content: str
    data: Dict = field(default_factory=dict)
    timestamp: float = 0.0
    priority: int = 0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()






DEFAULT_QUEUE_MAXSIZE = 100
DEFAULT_SEND_TIMEOUT = 0.1
DEFAULT_RECEIVE_TIMEOUT = 0.05


class SignalQueue:
    """
    线程安全的信号队列

    主线和支线通过此队列异步通信，互不阻塞
    """

    def __init__(self, maxsize: int = DEFAULT_QUEUE_MAXSIZE):
        self._queue = queue.PriorityQueue(maxsize=maxsize)
        self._history = BoundedList(maxlen=1000)
        self._lock = threading.Lock()

    def send(self, signal: EngineSignal, block: bool = False, timeout: float = DEFAULT_SEND_TIMEOUT):
        """发送信号"""
        try:
            self._queue.put((-signal.priority, signal), block=block, timeout=timeout)
            with self._lock:
                self._history.append(signal)
        except queue.Full:
            logger.warning("Signal queue full, dropping signal")



    def receive(self, block: bool = False, timeout: float = DEFAULT_RECEIVE_TIMEOUT) -> Optional[EngineSignal]:
        """接收信号"""
        try:
            priority, signal = self._queue.get(block=block, timeout=timeout)
            return signal
        except queue.Empty:
            return None

    def has_signals(self) -> bool:
        return not self._queue.empty()

    def get_history(self) -> List[EngineSignal]:
        with self._lock:
            return list(self._history)

    def clear(self):
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break





# ============================================================

# 任务一：主线引擎

# ============================================================



@dataclass
class MainEngineState:
    """主线引擎状态"""
    status: str = "idle"
    current_text: str = ""
    tokens_generated: int = 0
    signals_received: int = 0
    corrections_applied: int = 0
    interruptions: int = 0







class MainEngine:

    """

    主线引擎 - 负责高速生成文本



    设计原则：

    - 主线只负责生成，绝不等待支线

    - 支线不给信号，就继续出

    - 收到INTERRUPT信号时暂停/修正

    - 收到WARNING信号时记录但不打断

    """



    def __init__(self, signal_queue: SignalQueue,

                 on_generate: Optional[Callable] = None):

        self.signal_queue = signal_queue
        self.state = MainEngineState()
        self.on_generate = on_generate
        self._generation_log: BoundedList = BoundedList(maxlen=1000)
        self._correction_log: BoundedList = BoundedList(maxlen=500)



    def generate(self, prompt: str,

                 token_stream: List[str],

                 verbose: bool = True) -> Dict:

        """

        模拟主模型生成过程



        在实际接入中，这会被替换为：

        model.generate(prompt, callbacks=[self._on_token])



        :param prompt: 用户提示

        :param token_stream: 模拟的token流

        :param verbose: 是否打印日志

        :return: 生成结果

        """

        self.state = MainEngineState(status="generating", current_text=prompt)



        if verbose:
            logger.debug("=" * 70)
            logger.debug("[MAIN ENGINE] Generation started")
            logger.debug("=" * 70)
            logger.debug("Prompt: \"%s\"", prompt)



        full_text = prompt

        corrections = []



        for i, token in enumerate(token_stream):

            # 1. 检查支线发来的信号（非阻塞）

            signal = self.signal_queue.receive(block=False)

            while signal is not None:

                self.state.signals_received += 1

                self._handle_signal(signal, full_text, verbose)



                if signal.signal_type == SignalType.INTERRUPT:

                    correction = self._try_correct(signal, full_text, verbose)

                    if correction:

                        corrections.append(correction)

                        self.state.corrections_applied += 1



                signal = self.signal_queue.receive(block=False)



            # 2. 生成下一个token

            full_text += token

            self.state.tokens_generated += 1

            self.state.current_text = full_text



            # 3. 将新生成的内容推送给支线（非阻塞）

            self.signal_queue.send(EngineSignal(

                signal_type=SignalType.FEEDBACK,

                source="main",

                target="sub",

                content=f"new_token:{token}",

                data={"position": i, "full_text": full_text, "token": token}

            ), block=False)



            if verbose and i % 5 == 0:
                logger.debug("[MAIN] Token %d: generated '%s' | text length: %d", i, token, len(full_text))

        self.state.status = "completed"

        if verbose:
            logger.debug("=" * 70)
            logger.debug("[MAIN ENGINE] Generation completed")
            logger.debug("  Tokens: %d", self.state.tokens_generated)
            logger.debug("  Signals received: %d", self.state.signals_received)
            logger.debug("  Corrections applied: %d", self.state.corrections_applied)
            logger.debug("  Final text: \"%s\"", full_text)
            logger.debug("=" * 70)



        return {

            'prompt': prompt,

            'final_text': full_text,

            'tokens_generated': self.state.tokens_generated,

            'signals_received': self.state.signals_received,

            'corrections_applied': self.state.corrections_applied,

            'corrections': corrections,

            'generation_log': self._generation_log,

        }



    def _handle_signal(self, signal: EngineSignal, current_text: str,

                        verbose: bool):

        """处理来自支线的信号"""

        if signal.signal_type == SignalType.WARNING:

            if verbose:
                logger.debug("[MAIN] WARNING received: %s", signal.content)

            self._generation_log.append({

                'type': 'warning',

                'content': signal.content,

                'data': signal.data,

                'timestamp': signal.timestamp

            })



        elif signal.signal_type == SignalType.INTERRUPT:

            self.state.interruptions += 1

            if verbose:
                logger.warning("[MAIN] *** INTERRUPT received: %s ***", signal.content)

            self._generation_log.append({

                'type': 'interrupt',

                'content': signal.content,

                'data': signal.data,

                'timestamp': signal.timestamp

            })



        elif signal.signal_type == SignalType.FEEDBACK:

            if verbose:
                logger.debug("[MAIN] FEEDBACK received: %s", signal.content[:50])



    def _try_correct(self, signal: EngineSignal, current_text: str,

                      verbose: bool) -> Optional[Dict]:

        """尝试根据信号修正当前文本"""

        correction_data = signal.data

        if not correction_data:

            return None



        correction_signal = correction_data.get('correction_signal')

        if not correction_signal:

            return None



        target = correction_signal.target_token

        suggestions = correction_signal.suggested_tokens



        if verbose:
            logger.debug("[MAIN] Applying correction: suppress '%s', suggest %s", target, suggestions)



        self._correction_log.append({

            'target': target,

            'suggestions': suggestions,

            'reason': correction_signal.reason,

            'timestamp': time.time()

        })



        return {

            'target': target,

            'suggestions': suggestions,

            'reason': correction_signal.reason,

            'source': correction_signal.source_expert,

            'confidence': correction_signal.confidence

        }





# ============================================================

# 任务二：支线引擎（后台进程）

# ============================================================



@dataclass
class SubEngineStats:
    """支线引擎统计"""
    fragments_analyzed: int = 0
    deep_checks_performed: int = 0
    warnings_sent: int = 0
    interrupts_sent: int = 0
    fingerprints_learned: int = 0
    is_running: bool = False



SUB_ENGINE_LOOP_SLEEP = 0.01
SUB_ENGINE_JOIN_TIMEOUT = 2.0
FINGERPRINT_MIN_CONFIDENCE = 0.5
INTERRUPT_CONFIDENCE = 0.7
WARNING_CONFIDENCE = 0.4
FINGERPRINT_MATCH_THRESHOLD = 0.3
FP_ENTITY_SCORE = 0.2
FP_RELATION_SCORE = 0.25
FP_KEYWORD_SCORE = 0.3







class SubEngine:
    """
    支线引擎 - 后台异步运行，不阻塞主线

    子模块：
    1. 概念蛛网 (Router - 判断是否值得深查)
    2. 专家蜂巢 (NeuralSymbolicHiveInspector)
    3. 协同推理引擎 (内置)
    4. 逻辑指纹提取 (LogicFingerprintExtractor)
    5. 反洗质量监控 (EvolvingRuleStore)
    """

    def __init__(self, signal_queue: SignalQueue,
                 rule_store_path: str = None,
                 verbose: bool = False):
        self.signal_queue = signal_queue
        self.verbose = verbose
        self.encoder = get_global_encoder()
        self.router = Router()
        self.inspector = NeuralSymbolicHiveInspector(encoder=self.encoder)
        self.fingerprint_extractor = LogicFingerprintExtractor()
        self.rule_store = EvolvingRuleStore(rule_store_path)
        self.correction_generator = CorrectionSignalGenerator()
        self.stats = SubEngineStats()
        self._analysis_log: BoundedList = BoundedList(maxlen=1000)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()



    def start(self):
        """启动支线后台进程"""
        if self.stats.is_running:
            return
        self._stop_event.clear()
        self.stats.is_running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        if self.verbose:
            logger.debug("[SUB ENGINE] Background process started")

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=SUB_ENGINE_JOIN_TIMEOUT)
        self.stats.is_running = False
        if self.verbose:
            logger.debug("[SUB ENGINE] Background process stopped")

    def _run_loop(self):
        """支线主循环（在后台线程中运行）"""
        while not self._stop_event.is_set():
            try:
                signal = self.signal_queue.receive(block=True, timeout=0.1)
                if signal and signal.target == "sub":
                    self._process_fragment(signal)
            except Exception:
                logger.exception("[SubEngine] Background loop error")
                self._stop_event.wait(timeout=0.5)



    def _process_fragment(self, signal: EngineSignal):
        """处理从主线收到的文本片段"""
        data = signal.data
        if not data:
            return
        full_text = data.get('full_text', '')
        position = data.get('position', 0)
        token = data.get('token', '')
        self.stats.fragments_analyzed += 1

        decision = self.router.route(full_text)
        if not decision.should_inspect:
            return

        self.stats.deep_checks_performed += 1
        result = self.inspector.inspect(full_text, debug=False)
        judgments = result.get('all_judgments', [])

        self._analysis_log.append({
            'position': position, 'token': token,
            'text_length': len(full_text), 'domain': decision.domain,
            'complexity': decision.complexity_score,
            'judgments_count': len(judgments), 'timestamp': time.time()
        })

        if not judgments:
            return

        max_confidence = max(j.confidence for j in judgments)
        for judgment in judgments:
            if judgment.confidence >= FINGERPRINT_MIN_CONFIDENCE:
                fp = self.fingerprint_extractor.extract(judgment, full_text)
                self.rule_store.add_fingerprint(fp)
                self.stats.fingerprints_learned += 1

        if max_confidence >= INTERRUPT_CONFIDENCE:
            correction = None
            if judgments:
                correction = self.correction_generator.generate(judgments[0], full_text)
            self.signal_queue.send(EngineSignal(
                signal_type=SignalType.INTERRUPT, source="sub", target="main",
                content=f"Logic contradiction: {judgments[0].problem}",
                data={
                    'judgment': {
                        'problem': judgments[0].problem,
                        'detail': judgments[0].detail,
                        'confidence': judgments[0].confidence,
                        'expert': judgments[0].expert_name,
                        'domain': judgments[0].domain,
                    },
                    'correction_signal': correction,
                    'all_judgments_count': len(judgments)
                },
                priority=2
            ), block=False)
            self.stats.interrupts_sent += 1

        elif max_confidence >= WARNING_CONFIDENCE:
            self.signal_queue.send(EngineSignal(
                signal_type=SignalType.WARNING, source="sub", target="main",
                content=f"Potential issue: {judgments[0].problem}",
                data={
                    'judgment': {
                        'problem': judgments[0].problem,
                        'confidence': judgments[0].confidence,
                        'expert': judgments[0].expert_name,
                    }
                },
                priority=1
            ), block=False)
            self.stats.warnings_sent += 1



    def analyze_sync(self, text: str) -> Dict:
        """同步分析（用于非异步场景）"""
        decision = self.router.route(text)
        if not decision.should_inspect:
            return {'should_inspect': False, 'judgments': []}
        result = self.inspector.inspect(text, debug=False)
        judgments = result.get('all_judgments', [])
        self.stats.fragments_analyzed += 1
        self.stats.deep_checks_performed += 1
        for judgment in judgments:
            if judgment.confidence >= FINGERPRINT_MIN_CONFIDENCE:
                fp = self.fingerprint_extractor.extract(judgment, text)
                self.rule_store.add_fingerprint(fp)
                self.stats.fingerprints_learned += 1
        return {
            'should_inspect': True, 'domain': decision.domain,
            'complexity': decision.complexity_score,
            'judgments': judgments, 'total_issues': len(judgments)
        }

    def get_analysis_log(self) -> List[Dict]:
        return self._analysis_log

    def get_stats(self) -> Dict:
        return {
            'fragments_analyzed': self.stats.fragments_analyzed,
            'deep_checks_performed': self.stats.deep_checks_performed,
            'warnings_sent': self.stats.warnings_sent,
            'interrupts_sent': self.stats.interrupts_sent,
            'fingerprints_learned': self.stats.fingerprints_learned,
            'is_running': self.stats.is_running,
            'rule_store': self.rule_store.stats()
        }





# ============================================================

# 任务三：双引擎总装

# ============================================================





class DualEngineSystem:
    """
    双引擎异步协同系统

    主线专注干活，不被拖慢
    支线持续发散、联想、预警、进化
    两条线异步配合，信息通过队列传递，完全解耦
    """

    def __init__(self, rule_store_path: str = None):
        self.signal_queue = SignalQueue()
        self.main_engine = MainEngine(self.signal_queue)
        self.sub_engine = SubEngine(self.signal_queue, rule_store_path)
        self.correction_generator = CorrectionSignalGenerator()



    def run(self, prompt: str, token_stream: List[str],
            mode: str = "async", verbose: bool = True) -> Dict:
        start_time = time.time()
        if verbose:
            logger.info("DUAL ENGINE SYSTEM - %s MODE", "ASYNC" if mode == "async" else "SYNC")
            logger.info("Prompt: \"%s\"", prompt)
            logger.info("Tokens: %d, Mode: %s", len(token_stream), mode)

        if mode == "async":
            result = self._run_async(prompt, token_stream, verbose)
        else:
            result = self._run_sync(prompt, token_stream, verbose)

        elapsed = time.time() - start_time
        report = self._build_report(result, elapsed, verbose)
        return report



    def _run_async(self, prompt: str, token_stream: List[str],

                    verbose: bool) -> Dict:

        """异步模式：支线在后台线程运行"""

        self.sub_engine.start()

        self._sub_ready_event = threading.Event()
        self._sub_ready_event.wait(timeout=0.5)



        try:

            main_result = self.main_engine.generate(prompt, token_stream, verbose)

        finally:

            if self.signal_queue.has_signals():
                self._drain_event = threading.Event()
                self._drain_event.wait(timeout=1.0)

            self.sub_engine.stop()



        return {

            'mode': 'async',

            'main_result': main_result,

            'sub_stats': self.sub_engine.get_stats(),

            'signal_history': self.signal_queue.get_history(),

            'sub_analysis_log': self.sub_engine.get_analysis_log(),

        }



    def _run_sync(self, prompt: str, token_stream: List[str],

                   verbose: bool) -> Dict:

        """同步模式：主线每生成一段，支线同步检查"""

        full_text = prompt

        all_judgments = []

        all_signals = []

        corrections = []



        if verbose:
            logger.debug("=" * 70)
            logger.debug("[DUAL ENGINE] Sync mode started")
            logger.debug("=" * 70)



        for i, token in enumerate(token_stream):

            full_text += token



            # 支线同步检查

            sub_result = self.sub_engine.analyze_sync(full_text)



            if sub_result.get('judgments'):

                for judgment in sub_result['judgments']:

                    all_judgments.append(judgment)



                    # 生成信号

                    if judgment.confidence >= INTERRUPT_CONFIDENCE:

                        signal_type = SignalType.INTERRUPT

                        correction = self.correction_generator.generate(judgment, full_text)

                        if correction:

                            corrections.append(correction)

                    else:

                        signal_type = SignalType.WARNING



                    all_signals.append({

                        'type': signal_type.value,

                        'position': i,

                        'token': token,

                        'problem': judgment.problem,

                        'confidence': judgment.confidence,

                        'expert': judgment.expert_name,

                    })



                    if verbose and judgment.confidence >= 0.5:
                        icon = "[INTERRUPT]" if signal_type == SignalType.INTERRUPT else "[WARNING]"
                        logger.debug("[SUB] %s Token %d '%s': %s (conf=%.2f)",
                                     icon, i, token, judgment.problem, judgment.confidence)

            if verbose and i % 3 == 0:
                logger.debug("[MAIN] Token %d: '%s' | analyzed: %s",
                             i, token, sub_result.get('should_inspect', False))

        if verbose:
            logger.debug("=" * 70)
            logger.debug("[DUAL ENGINE] Sync mode completed")
            logger.debug("  Final text: \"%s\"", full_text)
            logger.debug("  Total judgments: %d", len(all_judgments))
            logger.debug("  Signals: %d", len(all_signals))
            logger.debug("  Corrections: %d", len(corrections))
            logger.debug("=" * 70)



        return {

            'mode': 'sync',

            'final_text': full_text,

            'all_judgments': all_judgments,

            'all_signals': all_signals,

            'corrections': corrections,

            'sub_stats': self.sub_engine.get_stats(),

            'sub_analysis_log': self.sub_engine.get_analysis_log(),

        }



    def _build_report(self, result: Dict, elapsed: float,

                       verbose: bool) -> Dict:

        """构建最终报告"""

        lines = []

        lines.append("\n" + "="*70)

        lines.append("DUAL ENGINE SYSTEM - FINAL REPORT")

        lines.append("="*70)



        mode = result.get('mode', 'unknown')

        lines.append(f"\n[Mode] {mode.upper()}")

        lines.append(f"[Elapsed] {elapsed:.3f}s")



        sub_stats = result.get('sub_stats', {})

        lines.append(f"\n[Sub Engine Stats]")

        lines.append(f"  Fragments analyzed: {sub_stats.get('fragments_analyzed', 0)}")

        lines.append(f"  Deep checks: {sub_stats.get('deep_checks_performed', 0)}")

        lines.append(f"  Warnings sent: {sub_stats.get('warnings_sent', 0)}")

        lines.append(f"  Interrupts sent: {sub_stats.get('interrupts_sent', 0)}")

        lines.append(f"  Fingerprints learned: {sub_stats.get('fingerprints_learned', 0)}")



        rule_stats = sub_stats.get('rule_store', {})

        lines.append(f"  Rule store: {rule_stats.get('total_fingerprints', 0)} fingerprints, {rule_stats.get('total_hits', 0)} hits")



        # 信号交互记录

        if mode == 'async':

            signal_history = result.get('signal_history', [])

            lines.append(f"\n[Signal History] {len(signal_history)} signals")

            for sig in signal_history:

                direction = f"{sig.source} -> {sig.target}"

                lines.append(f"  [{sig.signal_type.value}] {direction}: {sig.content[:60]}")



            main_result = result.get('main_result', {})

            lines.append(f"\n[Main Engine]")

            lines.append(f"  Final text: {main_result.get('final_text', '')}")

            lines.append(f"  Tokens: {main_result.get('tokens_generated', 0)}")

            lines.append(f"  Corrections: {main_result.get('corrections_applied', 0)}")

        else:

            all_signals = result.get('all_signals', [])

            lines.append(f"\n[Signals] {len(all_signals)} signals")

            for sig in all_signals:

                lines.append(f"  [{sig['type']}] Token {sig['position']}: {sig['problem']} (conf={sig['confidence']:.2f})")



            corrections = result.get('corrections', [])

            if corrections:

                lines.append(f"\n[Corrections] {len(corrections)}")

                for c in corrections:

                    lines.append(f"  Suppress '{c.target_token}', suggest {c.suggested_tokens}")

                    lines.append(f"    Reason: {c.reason}")



            lines.append(f"\n[Final Text] {result.get('final_text', '')}")



        report = "\n".join(lines)

        if verbose:
            logger.debug(report)



        result['report'] = report

        result['elapsed'] = elapsed

        return result





# ============================================================
# 端到端演示
# ============================================================

@dataclass
class LogicFingerprint:

    """逻辑指纹 - 一个矛盾的特征模式"""

    fingerprint_id: str

    entity_types: List[str]

    relation_types: List[str]

    contradiction_pattern: str

    domain: str

    semantic_vector_key: str

    confidence: float

    source_text: str

    timestamp: float

    hit_count: int = 0



    def to_dict(self) -> Dict:

        return {

            'fingerprint_id': self.fingerprint_id,

            'entity_types': self.entity_types,

            'relation_types': self.relation_types,

            'contradiction_pattern': self.contradiction_pattern,

            'domain': self.domain,

            'semantic_vector_key': self.semantic_vector_key,

            'confidence': self.confidence,

            'source_text': self.source_text,

            'timestamp': self.timestamp,

            'hit_count': self.hit_count

        }



    @classmethod

    def from_dict(cls, data: Dict) -> 'LogicFingerprint':

        return cls(**data)







@dataclass
class CorrectionSignal:

    """修正信号"""

    target_token: str

    suggested_tokens: List[str]

    logit_suppress: float

    logit_boost: float

    reason: str

    source_expert: str

    confidence: float







@dataclass
class InterceptionEvent:

    """拦截事件"""

    event_id: int

    token_position: int

    generated_text: str

    trigger_reason: str

    complexity_score: float

    domain: str

    judgments: List[ExpertJudgment] = field(default_factory=list)

    correction_signal: Optional[CorrectionSignal] = None

    action: str = "pass"  # "pass", "warn", "intercept"

    timestamp: float = 0.0


class LogicFingerprintExtractor:

    ENTITY_TYPE_MAP = {
        '小明': 'person', '小红': 'person', '李华': 'person', '张伟': 'person',
        '他': 'person', '她': 'person',
        '北京': 'city', '上海': 'city', '纽约': 'city', '东京': 'city',
        '伦敦': 'city', '巴黎': 'city',
        '中国': 'country', '美国': 'country', '日本': 'country',
        '太阳': 'celestial', '月亮': 'celestial',
        '水': 'substance', '冰': 'substance', '火': 'substance', '铁': 'substance',
        '闪电': 'phenomenon', '雪山': 'terrain',
    }

    RELATION_TYPE_MAP = {
        '吃': 'consume', '喝': 'consume',
        '走': 'move', '跑': 'move', '飞': 'move', '游': 'move', '步行': 'move',
        '在': 'locate', '位于': 'locate', '从': 'move_from', '到': 'move_to',
        '是': 'classify', '是一种': 'classify',
        '燃烧': 'state_change', '冰冻': 'state_change', '融化': 'state_change',
        '着火': 'state_change',
    }

    def extract(self, judgment: ExpertJudgment, original_text: str) -> LogicFingerprint:
        entity_types = self._extract_entity_types(original_text)
        relation_types = self._extract_relation_types(original_text)
        pattern = self._build_pattern(judgment, entity_types, relation_types)
        semantic_key = self._build_semantic_key(original_text, judgment)
        fp_id = self._compute_fingerprint_id(entity_types, relation_types, pattern)

        return LogicFingerprint(
            fingerprint_id=fp_id, entity_types=entity_types,
            relation_types=relation_types, contradiction_pattern=pattern,
            domain=judgment.domain, semantic_vector_key=semantic_key,
            confidence=judgment.confidence, source_text=original_text[:100],
            timestamp=time.time(), hit_count=0
        )

    def _extract_entity_types(self, text: str) -> List[str]:
        types = set()
        for entity, etype in self.ENTITY_TYPE_MAP.items():
            if entity in text:
                types.add(etype)
        return sorted(types)

    def _extract_relation_types(self, text: str) -> List[str]:
        types = set()
        for relation, rtype in self.RELATION_TYPE_MAP.items():
            if relation in text:
                types.add(rtype)
        return sorted(types)

    def _build_pattern(self, judgment: ExpertJudgment, entity_types: List[str],
                       relation_types: List[str]) -> str:
        return f"{'+'.join(entity_types)}|{'+'.join(relation_types)}|{judgment.problem[:50]}"

    def _build_semantic_key(self, text: str, judgment: ExpertJudgment) -> str:
        key_parts = []
        for entity in self.ENTITY_TYPE_MAP:
            if entity in text:
                key_parts.append(entity)
        for relation in self.RELATION_TYPE_MAP:
            if relation in text:
                key_parts.append(relation)
        key_parts.append(judgment.problem[:30])
        return '|'.join(key_parts)

    def _compute_fingerprint_id(self, entity_types, relation_types, pattern) -> str:
        raw = f"{entity_types}:{relation_types}:{pattern}"
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


class EvolvingRuleStore:

    def __init__(self, filepath: str = None):
        if filepath is None:
            filepath = os.path.join(os.path.dirname(__file__), 'learned_rules.json')
        self.filepath = filepath
        self.fingerprints: Dict[str, LogicFingerprint] = {}
        self._filelock = FileLock(filepath + ".lock")
        self._dirty = False
        self._save_counter = 0
        self._SAVE_INTERVAL = 10
        self._load()

    def _load(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                for item in data.get('fingerprints', []):
                    fp = LogicFingerprint.from_dict(item)
                    self.fingerprints[fp.fingerprint_id] = fp
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning("[EvolvingRuleStore] Failed to load rules from %s: %s", self.filepath, e)
                self.fingerprints = {}

    def save(self) -> bool:
        data = {
            'version': '1.0', 'updated_at': time.time(),
            'total_fingerprints': len(self.fingerprints),
            'fingerprints': [fp.to_dict() for fp in self.fingerprints.values()]
        }
        try:
            os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
            with self._filelock, open(self.filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return True
        except OSError as e:
            logger.error("[EvolvingRuleStore] Failed to save rules to %s: %s", self.filepath, e)
            return False
        except Exception:
            logger.exception("[EvolvingRuleStore] Unexpected error saving rules to %s", self.filepath)
            return False

    def add_fingerprint(self, fp: LogicFingerprint):
        if fp.fingerprint_id in self.fingerprints:
            self.fingerprints[fp.fingerprint_id].hit_count += 1
            self.fingerprints[fp.fingerprint_id].confidence = max(
                self.fingerprints[fp.fingerprint_id].confidence, fp.confidence
            )
        else:
            self.fingerprints[fp.fingerprint_id] = fp
        self._dirty = True
        self._save_counter += 1
        self._maybe_save()

    def _maybe_save(self):
        if self._dirty and self._save_counter >= self._SAVE_INTERVAL:
            success = self.save()
            if success:
                self._dirty = False
                self._save_counter = 0

    def query(self, text: str) -> List[LogicFingerprint]:
        hits = []
        for fp in self.fingerprints.values():
            score = self._match_score(text, fp)
            if score > FINGERPRINT_MATCH_THRESHOLD:
                hits.append((fp, score))
        hits.sort(key=lambda x: -x[1])
        return [fp for fp, score in hits]

    def _match_score(self, text: str, fp: LogicFingerprint) -> float:
        score = 0.0
        for entity, etype in LogicFingerprintExtractor.ENTITY_TYPE_MAP.items():
            if entity in text and etype in fp.entity_types:
                score += FP_ENTITY_SCORE
        for relation, rtype in LogicFingerprintExtractor.RELATION_TYPE_MAP.items():
            if relation in text and rtype in fp.relation_types:
                score += FP_RELATION_SCORE
        if fp.semantic_vector_key:
            key_parts = fp.semantic_vector_key.split('|')
            matched = sum(1 for p in key_parts if p in text)
            if key_parts:
                score += FP_KEYWORD_SCORE * (matched / len(key_parts))
        return min(score, 1.0)

    def stats(self) -> Dict:
        return {
            'total_fingerprints': len(self.fingerprints),
            'total_hits': sum(fp.hit_count for fp in self.fingerprints.values()),
            'domains': list(set(fp.domain for fp in self.fingerprints.values())),
        }


class CorrectionSignalGenerator:

    CORRECTION_RULES = {
        'location_conflict': {
            '纽约': {'suggest': ['北京', '上海'], 'reason': '与前文位置冲突'},
            '伦敦': {'suggest': ['北京', '上海'], 'reason': '与前文位置冲突'},
            '巴黎': {'suggest': ['北京', '上海'], 'reason': '与前文位置冲突'},
            '东京': {'suggest': ['北京', '上海'], 'reason': '与前文位置冲突'},
        },
        'consume_impossible': {
            '太阳': {'suggest': ['苹果', '面包', '米饭'], 'reason': '太阳不可食用'},
            '石头': {'suggest': ['苹果', '面包', '米饭'], 'reason': '石头不可食用'},
            '铁': {'suggest': ['苹果', '面包', '米饭'], 'reason': '铁不可食用'},
        },
        'state_change_impossible': {
            '燃烧': {'suggest': ['灭火', '冷却'], 'reason': '该物体不能燃烧'},
            '冰冻': {'suggest': ['加热', '融化'], 'reason': '该物体不能冰冻'},
        },
    }

    def generate(self, judgment: ExpertJudgment,
                 context: str) -> Optional[CorrectionSignal]:
        conflict_type = self._classify_conflict(judgment)
        if not conflict_type:
            return None
        rules = self.CORRECTION_RULES.get(conflict_type, {})
        for target_token, rule in rules.items():
            if target_token in context or target_token in judgment.problem:
                return CorrectionSignal(
                    target_token=target_token, suggested_tokens=rule['suggest'],
                    logit_suppress=-10.0, logit_boost=5.0,
                    reason=rule['reason'], source_expert=judgment.expert_name,
                    confidence=judgment.confidence
                )
        return None

    def _classify_conflict(self, judgment: ExpertJudgment) -> Optional[str]:
        problem = judgment.problem
        if '位置' in problem or 'location' in problem.lower():
            return 'location_conflict'
        if '吃' in problem or 'consume' in problem.lower():
            return 'consume_impossible'
        if '燃烧' in problem or '冰冻' in problem or 'state' in problem.lower():
            return 'state_change_impossible'
        return None






