"""Load and validate generation configuration from YAML files or CLI args."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass
class SamplingConfig:
    """Sampling parameters for text generation."""

    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = -1
    max_tokens: int = 256
    stop: list[str] = field(default_factory=list)
    seed: int | None = None
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    repetition_penalty: float = 1.0


@dataclass
class EngineConfig:
    """LLM engine initialization parameters."""

    model: str = "facebook/opt-125m"
    tensor_parallel_size: int = 1
    dtype: str = "auto"
    quantization: str | None = None
    gpu_memory_utilization: float = 0.9
    max_model_len: int | None = None
    trust_remote_code: bool = False
    enforce_eager: bool = False
    seed: int = 0


@dataclass
class GenerationConfig:
    """Complete configuration for an offline generation run."""

    engine: EngineConfig = field(default_factory=EngineConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    prompts: list[str] = field(default_factory=list)


def load_config(path: str | Path) -> GenerationConfig:
    """Load generation config from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        A GenerationConfig populated from the file contents.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the file contains invalid YAML.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    logger.info("Loading config from %s", path)
    with open(path) as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    engine_data = raw.get("engine", {})
    sampling_data = raw.get("sampling", {})
    prompts = raw.get("prompts", [])

    config = GenerationConfig(
        engine=EngineConfig(**engine_data),
        sampling=SamplingConfig(**sampling_data),
        prompts=prompts,
    )
    logger.info("Loaded config: model=%s, %d prompts", config.engine.model, len(config.prompts))
    return config
