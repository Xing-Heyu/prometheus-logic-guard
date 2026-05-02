"""
exceptions.py - Prometheus LogicGuard
Custom exception hierarchy.
"""


class PrometheusGuardError(Exception):
    pass


class ConfigurationError(PrometheusGuardError):
    pass


class EncoderError(PrometheusGuardError):
    pass


class ExperienceMemoryError(PrometheusGuardError):
    pass


class MemoryWriteError(ExperienceMemoryError):
    pass


class MemoryReadError(ExperienceMemoryError):
    pass


class RouterError(PrometheusGuardError):
    pass


class ExpertError(PrometheusGuardError):
    pass


class AdversarialError(PrometheusGuardError):
    pass


class CertaintyError(PrometheusGuardError):
    pass


class InspectionError(PrometheusGuardError):
    pass
