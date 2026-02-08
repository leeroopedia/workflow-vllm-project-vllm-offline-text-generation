"""Process and format generation outputs."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.outputs import RequestOutput

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """A single generation result with metadata."""

    prompt: str
    generated_text: str
    finish_reason: str | None
    num_tokens: int


def extract_texts(outputs: list[RequestOutput]) -> list[str]:
    """Extract generated text strings from RequestOutput objects.

    Args:
        outputs: List of RequestOutput from LLM.generate().

    Returns:
        List of generated text strings.
    """
    return [output.outputs[0].text for output in outputs]


def parse_results(outputs: list[RequestOutput]) -> list[GenerationResult]:
    """Parse RequestOutput objects into structured GenerationResult objects.

    Args:
        outputs: List of RequestOutput from LLM.generate().

    Returns:
        List of GenerationResult with prompt, text, finish_reason, and token count.
    """
    results = []
    for output in outputs:
        completion = output.outputs[0]
        results.append(
            GenerationResult(
                prompt=output.prompt or "",
                generated_text=completion.text,
                finish_reason=completion.finish_reason,
                num_tokens=len(completion.token_ids),
            )
        )
    return results


def format_outputs(outputs: list[RequestOutput], verbose: bool = False) -> str:
    """Format generation outputs as a human-readable string.

    Args:
        outputs: List of RequestOutput from LLM.generate().
        verbose: If True, include finish reason and token count.

    Returns:
        Formatted string of all prompt-output pairs.
    """
    lines = ["\nGenerated Outputs:", "=" * 70]

    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        lines.append(f"Prompt:    {prompt!r}")
        lines.append(f"Output:    {generated_text!r}")
        if verbose:
            completion = output.outputs[0]
            lines.append(f"Finish:    {completion.finish_reason}")
            lines.append(f"Tokens:    {len(completion.token_ids)}")
        lines.append("-" * 70)

    return "\n".join(lines)


def save_results_jsonl(outputs: list[RequestOutput], path: str) -> None:
    """Save generation results to a JSON Lines file.

    Args:
        outputs: List of RequestOutput from LLM.generate().
        path: Output file path.
    """
    results = parse_results(outputs)
    with open(path, "w") as f:
        for result in results:
            record = {
                "prompt": result.prompt,
                "generated_text": result.generated_text,
                "finish_reason": result.finish_reason,
                "num_tokens": result.num_tokens,
            }
            f.write(json.dumps(record) + "\n")
    logger.info("Saved %d results to %s", len(results), path)
