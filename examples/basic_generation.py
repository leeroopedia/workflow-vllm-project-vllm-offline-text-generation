#!/usr/bin/env python3
"""
Minimal example: offline text generation with vLLM.

This is the simplest way to generate text with vLLM. It demonstrates
the core three-step pattern: create SamplingParams, create LLM, generate.
"""

from vllm import LLM, SamplingParams


def main():
    # Step 1: Define sampling parameters
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

    # Step 2: Initialize the LLM engine
    llm = LLM(model="facebook/opt-125m")

    # Step 3: Generate text from prompts
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    outputs = llm.generate(prompts, sampling_params)

    # Step 4: Process outputs
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


if __name__ == "__main__":
    main()
