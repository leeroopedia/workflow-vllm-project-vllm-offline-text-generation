# vLLM Offline Text Generation

> High-throughput batch text generation using vLLM's offline inference engine with PagedAttention and continuous batching.

## Overview

### What is this?

A ready-to-use workflow for generating text completions from one or more prompts using vLLM in offline (non-server) mode. Instead of launching an API server, you run batch generation directly from a script -- ideal for processing large prompt sets, evaluation pipelines, and data generation tasks.

### Why use this?

vLLM's offline inference engine provides significantly higher throughput than naive sequential generation by using **PagedAttention** for efficient GPU memory management and **continuous batching** to keep the GPU saturated. This workflow packages that capability into a clean, configurable project you can adapt immediately.

Without this, you'd either write boilerplate code from scratch each time or run a full API server just to process a batch of prompts.

### When to use this?

Use this workflow when you have a set of text prompts and need to generate completions without running a persistent server.

**Example use cases:**
- Batch-processing thousands of prompts for dataset generation
- Running evaluation scripts against language models
- Prototyping prompt strategies with different sampling parameters
- Generating synthetic training data from instruction templates

---

## Quick Start

### Prerequisites

- Python 3.9+
- NVIDIA GPU with CUDA 12.x (or ROCm for AMD GPUs)
- Sufficient GPU memory for the target model (~1GB for `opt-125m`, ~16GB for 7B models)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vllm-project-vllm-offline-text-generation.git
cd workflow-vllm-project-vllm-offline-text-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run with default config (opt-125m model, sample prompts)
python scripts/generate.py --config config/default.yaml

# Provide prompts inline
python scripts/generate.py --model facebook/opt-125m --prompts "Hello, my name is" "The future of AI is"

# Greedy decoding (deterministic output)
python scripts/generate.py --config config/greedy.yaml

# Save results to file
python scripts/generate.py --config config/default.yaml --output results.jsonl --verbose
```

---

## Project Structure

```
workflow-vllm-project-vllm-offline-text-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml            # Default generation config
│   └── greedy.yaml             # Deterministic decoding config
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── loader.py           # YAML config loading and validation
│   ├── engine/
│   │   ├── __init__.py
│   │   └── initializer.py      # LLM and SamplingParams creation
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── batch.py            # Batch generation runner
│   │   └── output.py           # Output formatting and export
│   └── utils/
│       ├── __init__.py
│       └── prompts.py          # Prompt loading from files
├── scripts/
│   ├── generate.py             # Main entry point: batch generation
│   └── chat.py                 # Chat-style generation entry point
└── examples/
    ├── basic_generation.py     # Minimal generation example
    ├── chat_generation.py      # Chat conversation example
    └── advanced_sampling.py    # Sampling strategy comparison
```

**Why this structure?** The project separates concerns into `config/` (what to generate), `src/` (how to generate), `scripts/` (entry points), and `examples/` (learning material). The `src/` package mirrors the vLLM workflow steps: configure, initialize engine, generate, process outputs. This makes it straightforward to modify any single step without touching the others.

---

## Configuration

Generation runs are controlled by YAML config files in `config/`. Any config value can be overridden with CLI flags.

### Key Parameters

#### Engine Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `engine.model` | HuggingFace model ID or local path | `facebook/opt-125m` |
| `engine.tensor_parallel_size` | Number of GPUs for tensor parallelism | `1` |
| `engine.dtype` | Model dtype: `auto`, `float16`, `bfloat16` | `auto` |
| `engine.quantization` | Quantization method: `awq`, `gptq`, `fp8`, or `null` | `null` |
| `engine.gpu_memory_utilization` | Fraction of GPU memory allocated to KV cache | `0.9` |
| `engine.max_model_len` | Override max context length | model default |
| `engine.trust_remote_code` | Allow custom model code from HuggingFace Hub | `false` |

#### Sampling Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `sampling.temperature` | Controls randomness (0.0 = greedy, higher = more random) | `0.8` |
| `sampling.top_p` | Nucleus sampling threshold | `0.95` |
| `sampling.top_k` | Top-k filtering (-1 = disabled) | `-1` |
| `sampling.max_tokens` | Maximum output tokens per request | `256` |
| `sampling.stop` | Stop sequences to terminate generation | `[]` |
| `sampling.seed` | Random seed for reproducibility | `null` |
| `sampling.repetition_penalty` | Repetition penalty (1.0 = none) | `1.0` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six steps:

1. **Install vLLM** -- `pip install -r requirements.txt`
2. **Configure sampling parameters** -- Set temperature, top_p, max_tokens in config or via CLI
3. **Initialize the LLM engine** -- Loads model weights, allocates KV cache, prepares CUDA graphs
4. **Prepare prompts** -- Provide inline, from config, or from a file (.txt, .json, .jsonl)
5. **Run batch generation** -- vLLM handles continuous batching and scheduling automatically
6. **Process outputs** -- Print to console, save as JSONL, or use programmatically

### Prompt Sources

```bash
# Inline prompts
python scripts/generate.py --prompts "Hello" "World"

# From a text file (one prompt per line)
python scripts/generate.py --prompts-file my_prompts.txt

# From a JSON array
python scripts/generate.py --prompts-file my_prompts.json

# From a JSONL file
python scripts/generate.py --prompts-file my_prompts.jsonl

# From the config file
python scripts/generate.py --config config/default.yaml
```

### Chat-Style Generation

For instruction-tuned models, use the chat script which automatically applies the model's chat template:

```bash
python scripts/chat.py --model meta-llama/Llama-3.2-1B-Instruct --message "Explain quantum computing"
python scripts/chat.py --model meta-llama/Llama-3.2-1B-Instruct --system "You are a poet." --message "Write about the ocean"
```

### Multi-GPU Inference

```bash
python scripts/generate.py --model meta-llama/Llama-3.1-70B-Instruct --tensor-parallel-size 4
```

### Saving Results

```bash
# Save to JSONL (each line: {"prompt", "generated_text", "finish_reason", "num_tokens"})
python scripts/generate.py --config config/default.yaml --output results.jsonl
```

### Using as a Library

```python
from src.config.loader import load_config
from src.engine.initializer import create_llm, create_sampling_params
from src.generation.batch import run_generation
from src.generation.output import extract_texts

config = load_config("config/default.yaml")
llm = create_llm(config.engine)
params = create_sampling_params(config.sampling)
outputs = run_generation(llm, config.prompts, params)
texts = extract_texts(outputs)
```

---

## Examples

The `examples/` directory contains standalone scripts that demonstrate specific patterns:

| Example | Description |
|---------|-------------|
| `basic_generation.py` | Minimal three-step generation (SamplingParams, LLM, generate) |
| `chat_generation.py` | Chat-style generation with `LLM.chat()` |
| `advanced_sampling.py` | Compare greedy, low-temp, high-temp, top-k, and repetition penalty |

Run any example:
```bash
python examples/basic_generation.py
```

---

## References

- [vLLM GitHub Repository](https://github.com/vllm-project/vllm)
- [vLLM Documentation](https://docs.vllm.ai)
- [PagedAttention Paper](https://arxiv.org/abs/2309.06180) -- Efficient Memory Management for Large Language Model Serving with PagedAttention

---

## License

Apache-2.0
