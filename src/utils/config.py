"""
Configuration loading utilities.

Loads YAML experiment configs and maps them to the argument dataclasses
used by the training pipeline.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from src.training.arguments import DataArguments, ModelArguments, TrainingArguments

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If config file does not exist.
        yaml.YAMLError: If config file is malformed.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    logger.info(f"Loading config from: {config_path}")
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config


def config_to_args(
    config: Dict[str, Any],
) -> Tuple[ModelArguments, DataArguments, TrainingArguments]:
    """Convert a config dict to argument dataclass instances.

    Maps the YAML config sections (model, data, training) to the
    corresponding argument dataclasses.

    Args:
        config: Configuration dict with "model", "data", and "training" keys.

    Returns:
        Tuple of (ModelArguments, DataArguments, TrainingArguments).
    """
    model_config = config.get("model", {})
    data_config = config.get("data", {})
    training_config = config.get("training", {})

    model_args = ModelArguments(**{
        k: v for k, v in model_config.items()
        if hasattr(ModelArguments, k)
    })

    data_args = DataArguments(**{
        k: v for k, v in data_config.items()
        if hasattr(DataArguments, k)
    })

    training_args = TrainingArguments(**{
        k: v for k, v in training_config.items()
    })

    return model_args, data_args, training_args
