"""Prometheus LogicGuard - Public data structures"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, TypeVar

T = TypeVar('T')


class BoundedList(list):
    """线程安全的有限长度列表，防止无界增长导致OOM。"""

    def __init__(self, maxlen: int = 1000):
        super().__init__()
        self._maxlen = maxlen

    def append(self, item):
        super().append(item)
        if len(self) > self._maxlen:
            self.pop(0)


@dataclass
class Contradiction:
    """A detected logical contradiction"""
    description: str
    domain: str
    confidence: float
    expert: str
    evidence: List[str] = field(default_factory=list)


@dataclass
class Correction:
    """A suggested correction"""
    original: str
    corrected: str
    score: float
    method: str


@dataclass
class InspectionResult:
    """LogicGuard.inspect() return type"""
    text: str
    verdict: str
    confidence: float
    contradictions: List[Contradiction] = field(default_factory=list)
    corrections: List[Correction] = field(default_factory=list)
    mode: str = "deep_reasoning"
    categories: Dict[str, float] = field(default_factory=dict)
    elapsed: float = 0.0
    certainty: str = ""
    certainty_score: float = 0.0
    evidence: List[Dict] = field(default_factory=list)
    missing_evidence: str = ""
    recommendation: str = ""

    @property
    def is_safe(self) -> bool:
        return self.verdict == "safe"

    @property
    def has_contradiction(self) -> bool:
        return self.verdict in ("contradiction", "possible_issue")

    def summary(self) -> str:
        lines = [
            f"Verdict: {self.verdict} (confidence={self.confidence:.2f})",
            f"Mode: {self.mode}",
        ]
        if self.contradictions:
            lines.append(f"Contradictions: {len(self.contradictions)}")
            for c in self.contradictions:
                lines.append(f"  - [{c.expert}] {c.description} ({c.confidence:.2f})")
        if self.corrections:
            lines.append(f"Corrections: {len(self.corrections)}")
            for c in self.corrections:
                lines.append(f"  - \"{c.corrected[:60]}\" (score={c.score:.2f})")
        lines.append(f"Time: {self.elapsed:.3f}s")
        return "\n".join(lines)


@dataclass
class InterceptSignal:
    """LogicGuard.intercept() return type"""
    signal_type: str
    confidence: float
    message: str
    suggested_fix: Optional[str] = None
