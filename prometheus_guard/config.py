"""
config.py - Prometheus LogicGuard
Configuration loader for external thresholds, weights, and switches.
"""
import os
import yaml
from typing import Dict, Any, List, Optional

from prometheus_guard.logger import get_logger
from prometheus_guard.exceptions import ConfigurationError

logger = get_logger("prometheus_guard.config")

_DEFAULT_CONFIG = {
    'routing': {
        'complexity_threshold': 0.3,
        'top_k_experts': 3,
        'min_expert_score': 0.05,
    },
    'adversarial': {
        'score_threshold': 0.5,
        'num_proposals': 3,
        'collaboration_max_rounds': 3,
    },
    'discriminator': {
        'reliability_threshold': 0.5,
    },
    'intuition': {
        'threshold': 0.85,
        'min_similarity': 0.3,
    },
    'memory': {
        'tune_check_interval': 10,
        'min_experiences_for_tune': 3,
        'tune_batch_size': 5,
    },
    'certainty': {
        'accuracy_threshold': 0.8,
    },
    'encoder': {
        'model_name': 'all-MiniLM-L6-v2',
    },
    'commonsense': {
        'cache_path': None,
    },
    'experience_memory': {
        'storage_dir': 'data/experience',
        'max_entries': 100000,
        'decay_factor': 0.995,
        'min_weight': 0.1,
        'trigger_count': 1000,
        'top_k_retrieval': 5,
        'semantic_threshold': 0.3,
        'fusion_weights': {'semantic': 0.5, 'entity': 0.3, 'type': 0.2},
    },
    'logging': {
        'level': 'WARNING',
        'log_file': None,
        'format': '%(asctime)s [%(name)s] %(levelname)s: %(message)s',
        'date_format': '%Y-%m-%d %H:%M:%S',
    },
}


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration from YAML file, falling back to defaults."""
    import copy
    config = copy.deepcopy(_DEFAULT_CONFIG)

    if config_path is None:
        config_path = os.path.join(os.path.dirname(__file__), 'config.yaml')

    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                user_config = yaml.safe_load(f)
            if user_config:
                _deep_update(config, user_config)
        except yaml.YAMLError as e:
            logger.warning("Invalid YAML in config %s: %s", config_path, e)
        except (OSError, IOError) as e:
            logger.warning("Cannot read config %s: %s", config_path, e)

    errors = validate_config(config)
    if errors:
        logger.warning("Configuration validation warnings: %s", "; ".join(errors))

    return config


def _deep_update(base: dict, override: dict):
    for key, value in override.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            _deep_update(base[key], value)
        else:
            base[key] = value


def validate_config(config: Dict[str, Any]) -> List[str]:
    """Validate configuration values, returning a list of error messages."""
    errors = []
    routing = config.get('routing', {})
    if not 0 <= routing.get('complexity_threshold', 0.3) <= 1:
        errors.append("routing.complexity_threshold must be between 0 and 1")
    if routing.get('top_k_experts', 3) < 1:
        errors.append("routing.top_k_experts must be >= 1")
    adversarial = config.get('adversarial', {})
    if not 0 <= adversarial.get('score_threshold', 0.5) <= 1:
        errors.append("adversarial.score_threshold must be between 0 and 1")
    intuition = config.get('intuition', {})
    if not 0 <= intuition.get('threshold', 0.85) <= 1:
        errors.append("intuition.threshold must be between 0 and 1")
    em = config.get('experience_memory', {})
    if em.get('max_entries', 100000) < 100:
        errors.append("experience_memory.max_entries must be >= 100")
    if not 0 <= em.get('decay_factor', 0.995) <= 1:
        errors.append("experience_memory.decay_factor must be between 0 and 1")
    if em.get('top_k_retrieval', 5) < 1:
        errors.append("experience_memory.top_k_retrieval must be >= 1")
    fusion = em.get('fusion_weights', {})
    if fusion:
        fw_sum = sum(fusion.values())
        if not 0.99 <= fw_sum <= 1.01:
            errors.append(f"experience_memory.fusion_weights must sum to ~1.0, got {fw_sum}")
    return errors
