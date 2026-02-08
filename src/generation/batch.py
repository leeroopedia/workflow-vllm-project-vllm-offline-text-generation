"""Run batch text generation using the vLLM engine."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm import LLM, SamplingParams
    from vllm.outputs import RequestOutput

logger = logging.getLogger(__name__)


def run_generation(
    llm: LLM,
    prompts: list[str],
    sampling_params: SamplingParams,
    use_tqdm: bool = True,
) -> list[RequestOutput]:
    """Submit prompts for batch generation.

    vLLM handles continuous batching, scheduling, and KV cache management
    automatically across all requests.

    Args:
        llm: An initialized vLLM LLM instance.
        prompts: List of text prompts to generate completions for.
        sampling_params: Sampling parameters controlling generation behavior.
        use_tqdm: Whether to display a progress bar.

    Returns:
        A list of RequestOutput objects, one per input prompt.
    """
    logger.info("Starting batch generation for %d prompts", len(prompts))
    outputs = llm.generate(prompts, sampling_params, use_tqdm=use_tqdm)
    logger.info("Generation complete: %d outputs produced", len(outputs))
    return outputs
