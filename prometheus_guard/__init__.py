"""Prometheus LogicGuard - Pluggable logic quality-control plugin"""
from prometheus_guard.guard import LogicGuard
from prometheus_guard.schemas import InspectionResult, Contradiction, Correction, InterceptSignal
from prometheus_guard.signals import CertaintyLevel, SignalType
from prometheus_guard.reflection import ReflectionLoop
from prometheus_guard.evolution import EvolutionLoop, EvolutionRecord
from prometheus_guard.self_play import SelfPlayGenerator
from prometheus_guard.memory import SystemIdentity
from prometheus_guard.encoder import get_global_encoder
from prometheus_guard.exceptions import (
    PrometheusGuardError, ConfigurationError, EncoderError,
    ExperienceMemoryError, MemoryWriteError, MemoryReadError,
    RouterError, ExpertError, AdversarialError,
    CertaintyError, InspectionError,
)
from prometheus_guard.logger import configure_logging, get_logger

__version__ = "1.1.0"


def get_encoder():
    return get_global_encoder()


__all__ = [
    "LogicGuard", "InspectionResult", "Contradiction", "Correction",
    "InterceptSignal", "CertaintyLevel", "SignalType",
    "ReflectionLoop", "EvolutionLoop", "EvolutionRecord",
    "SelfPlayGenerator", "SystemIdentity",
    "PrometheusGuardError", "ConfigurationError", "EncoderError",
    "ExperienceMemoryError", "MemoryWriteError", "MemoryReadError",
    "RouterError", "ExpertError", "AdversarialError",
    "CertaintyError", "InspectionError",
    "configure_logging", "get_logger", "get_encoder",
]
