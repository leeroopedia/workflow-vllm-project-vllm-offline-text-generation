"""Initialize the vLLM engine and sampling parameters."""

from __future__ import annotations

import logging

from vllm import LLM, SamplingParams

from src.config.loader import EngineConfig, SamplingConfig

logger = logging.getLogger(__name__)


def create_llm(config: EngineConfig) -> LLM:
    """Create and initialize a vLLM LLM instance.

    This loads the model weights, allocates KV cache via PagedAttention,
    and prepares CUDA graphs for optimized execution.

    Args:
        config: Engine configuration specifying model and hardware settings.

    Returns:
        An initialized LLM instance ready for generation.
    """
    logger.info("Initializing LLM with model=%s", config.model)
    logger.info(
        "Engine settings: dtype=%s, tp=%d, gpu_mem=%.2f",
        config.dtype,
        config.tensor_parallel_size,
        config.gpu_memory_utilization,
    )

    kwargs: dict = {
        "model": config.model,
        "tensor_parallel_size": config.tensor_parallel_size,
        "dtype": config.dtype,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "trust_remote_code": config.trust_remote_code,
        "enforce_eager": config.enforce_eager,
        "seed": config.seed,
    }

    if config.quantization is not None:
        kwargs["quantization"] = config.quantization
    if config.max_model_len is not None:
        kwargs["max_model_len"] = config.max_model_len

    llm = LLM(**kwargs)
    logger.info("LLM initialized successfully")
    return llm


def create_sampling_params(config: SamplingConfig) -> SamplingParams:
    """Create vLLM SamplingParams from a SamplingConfig.

    Args:
        config: Sampling configuration with temperature, top_p, etc.

    Returns:
        A SamplingParams instance for use with LLM.generate().
    """
    kwargs: dict = {
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "frequency_penalty": config.frequency_penalty,
        "presence_penalty": config.presence_penalty,
        "repetition_penalty": config.repetition_penalty,
    }

    if config.top_k > 0:
        kwargs["top_k"] = config.top_k
    if config.stop:
        kwargs["stop"] = config.stop
    if config.seed is not None:
        kwargs["seed"] = config.seed

    params = SamplingParams(**kwargs)
    logger.info(
        "SamplingParams: temperature=%.2f, top_p=%.2f, max_tokens=%d",
        config.temperature,
        config.top_p,
        config.max_tokens,
    )
    return params
