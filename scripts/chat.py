#!/usr/bin/env python3
"""
Offline chat-style generation using vLLM.

Generate responses from chat/instruction-tuned models using conversation
format with system, user, and assistant roles. The model's chat template
is applied automatically.

Usage:
    python scripts/chat.py
    python scripts/chat.py --model meta-llama/Llama-3.2-1B-Instruct
    python scripts/chat.py --model meta-llama/Llama-3.2-1B-Instruct --message "Explain quantum computing"
    python scripts/chat.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.loader import EngineConfig, SamplingConfig
from src.engine.initializer import create_llm, create_sampling_params
from src.utils.prompts import build_chat_messages

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("--model", type=str, default="facebook/opt-125m", help="HuggingFace model ID")
    parser.add_argument("--message", type=str, default=None, help="User message to send")
    parser.add_argument("--system", type=str, default="You are a helpful assistant.", help="System prompt")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max output tokens")
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--trust-remote-code", action="store_true", help="Allow custom model code")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Build engine config
    engine_config = EngineConfig(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=args.trust_remote_code,
    )

    # Build sampling config
    sampling_config = SamplingConfig(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    # Prepare conversations
    if args.message:
        user_messages = [args.message]
    else:
        user_messages = [
            "Hello! How are you today?",
            "Write a short poem about programming.",
            "What are the benefits of open-source software?",
        ]

    conversations = [
        build_chat_messages(msg, system_message=args.system)
        for msg in user_messages
    ]

    # Initialize engine
    llm = create_llm(engine_config)
    sampling_params = create_sampling_params(sampling_config)

    # Run chat generation
    logger.info("Running chat generation for %d conversations", len(conversations))
    outputs = llm.chat(conversations, sampling_params, use_tqdm=True)

    # Display results
    print("\nChat Outputs:")
    print("=" * 70)
    for conversation, output in zip(conversations, outputs):
        user_msg = conversation[-1]["content"]
        response = output.outputs[0].text
        print(f"User:      {user_msg}")
        print(f"Assistant: {response}")
        print("-" * 70)

    logger.info("Chat generation complete!")


if __name__ == "__main__":
    main()
