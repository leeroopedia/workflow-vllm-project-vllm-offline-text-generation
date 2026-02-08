"""Prompt loading and preparation utilities."""

from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_prompts_from_file(path: str | Path) -> list[str]:
    """Load prompts from a text file (one prompt per line) or JSON file.

    Supported formats:
      - .txt: One prompt per line (blank lines are skipped)
      - .json: A JSON array of strings
      - .jsonl: One JSON string per line

    Args:
        path: Path to the prompts file.

    Returns:
        List of prompt strings.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file format is not supported.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompts file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".txt":
        with open(path) as f:
            prompts = [line.strip() for line in f if line.strip()]
    elif suffix == ".json":
        with open(path) as f:
            prompts = json.load(f)
        if not isinstance(prompts, list):
            raise ValueError("JSON prompts file must contain an array of strings")
    elif suffix == ".jsonl":
        prompts = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(json.loads(line))
    else:
        raise ValueError(f"Unsupported prompts file format: {suffix}. Use .txt, .json, or .jsonl")

    logger.info("Loaded %d prompts from %s", len(prompts), path)
    return prompts


def build_chat_messages(
    user_message: str,
    system_message: str | None = None,
) -> list[dict[str, str]]:
    """Build a chat conversation from a user message and optional system message.

    Args:
        user_message: The user's input message.
        system_message: Optional system prompt to set model behavior.

    Returns:
        List of message dicts with 'role' and 'content' keys.
    """
    messages: list[dict[str, str]] = []
    if system_message:
        messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": user_message})
    return messages
