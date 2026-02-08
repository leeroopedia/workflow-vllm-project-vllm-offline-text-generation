#!/usr/bin/env python3
"""
Offline batch text generation using vLLM.

Run batch text generation on a set of prompts using vLLM's high-throughput
inference engine with PagedAttention and continuous batching.

Usage:
    python scripts/generate.py
    python scripts/generate.py --config config/default.yaml
    python scripts/generate.py --model facebook/opt-125m --prompts "Hello world" "Tell me a joke"
    python scripts/generate.py --config config/greedy.yaml --output results.jsonl
    python scripts/generate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.loader import load_config, GenerationConfig, EngineConfig, SamplingConfig
from src.engine.initializer import create_llm, create_sampling_params
from src.generation.batch import run_generation
from src.generation.output import format_outputs, save_results_jsonl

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

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: uses built-in defaults)",
    )

    # Engine overrides
    engine_group = parser.add_argument_group("Engine options (override config)")
    engine_group.add_argument("--model", type=str, help="HuggingFace model ID or local path")
    engine_group.add_argument("--tensor-parallel-size", type=int, help="Number of GPUs")
    engine_group.add_argument("--dtype", type=str, choices=["auto", "float16", "bfloat16"], help="Model dtype")
    engine_group.add_argument("--quantization", type=str, help="Quantization method (awq, gptq, fp8)")
    engine_group.add_argument("--gpu-memory-utilization", type=float, help="GPU memory fraction for KV cache")
    engine_group.add_argument("--max-model-len", type=int, help="Max context length")
    engine_group.add_argument("--trust-remote-code", action="store_true", help="Allow custom model code")
    engine_group.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graphs")

    # Sampling overrides
    sampling_group = parser.add_argument_group("Sampling options (override config)")
    sampling_group.add_argument("--temperature", type=float, help="Sampling temperature")
    sampling_group.add_argument("--top-p", type=float, help="Nucleus sampling threshold")
    sampling_group.add_argument("--top-k", type=int, help="Top-k filtering")
    sampling_group.add_argument("--max-tokens", type=int, help="Max output tokens per request")
    sampling_group.add_argument("--seed", type=int, help="Random seed for reproducibility")

    # Prompt input
    prompt_group = parser.add_argument_group("Prompt input")
    prompt_group.add_argument("--prompts", nargs="+", type=str, help="Inline prompts to generate from")
    prompt_group.add_argument("--prompts-file", type=str, help="File containing prompts (.txt, .json, .jsonl)")

    # Output
    output_group = parser.add_argument_group("Output options")
    output_group.add_argument("--output", type=str, default=None, help="Save results to JSONL file")
    output_group.add_argument("--verbose", action="store_true", help="Show finish reason and token counts")
    output_group.add_argument("--no-tqdm", action="store_true", help="Disable progress bar")

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> GenerationConfig:
    """Build a GenerationConfig from CLI args, optionally loading a YAML base."""
    if args.config:
        config = load_config(args.config)
    else:
        config = GenerationConfig()

    # Apply engine overrides
    if args.model is not None:
        config.engine.model = args.model
    if args.tensor_parallel_size is not None:
        config.engine.tensor_parallel_size = args.tensor_parallel_size
    if args.dtype is not None:
        config.engine.dtype = args.dtype
    if args.quantization is not None:
        config.engine.quantization = args.quantization
    if args.gpu_memory_utilization is not None:
        config.engine.gpu_memory_utilization = args.gpu_memory_utilization
    if args.max_model_len is not None:
        config.engine.max_model_len = args.max_model_len
    if args.trust_remote_code:
        config.engine.trust_remote_code = True
    if args.enforce_eager:
        config.engine.enforce_eager = True

    # Apply sampling overrides
    if args.temperature is not None:
        config.sampling.temperature = args.temperature
    if args.top_p is not None:
        config.sampling.top_p = args.top_p
    if args.top_k is not None:
        config.sampling.top_k = args.top_k
    if args.max_tokens is not None:
        config.sampling.max_tokens = args.max_tokens
    if args.seed is not None:
        config.sampling.seed = args.seed

    # Apply prompt overrides
    if args.prompts:
        config.prompts = args.prompts
    elif args.prompts_file:
        from src.utils.prompts import load_prompts_from_file
        config.prompts = load_prompts_from_file(args.prompts_file)

    return config


def main() -> None:
    args = parse_args()
    config = build_config(args)

    if not config.prompts:
        logger.error("No prompts provided. Use --prompts, --prompts-file, or a config file with prompts.")
        sys.exit(1)

    logger.info("Starting offline text generation")
    logger.info("Model: %s", config.engine.model)
    logger.info("Prompts: %d", len(config.prompts))

    # Step 1: Initialize the LLM engine
    llm = create_llm(config.engine)

    # Step 2: Create sampling parameters
    sampling_params = create_sampling_params(config.sampling)

    # Step 3: Run batch generation
    outputs = run_generation(
        llm=llm,
        prompts=config.prompts,
        sampling_params=sampling_params,
        use_tqdm=not args.no_tqdm,
    )

    # Step 4: Process and display outputs
    print(format_outputs(outputs, verbose=args.verbose))

    # Step 5: Save results if output path specified
    if args.output:
        save_results_jsonl(outputs, args.output)
        logger.info("Results saved to %s", args.output)

    logger.info("Generation complete!")


if __name__ == "__main__":
    main()
