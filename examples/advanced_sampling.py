#!/usr/bin/env python3
"""
Example: exploring different sampling strategies with vLLM.

Demonstrates how temperature, top_p, top_k, and other parameters
affect the generation output.
"""

from vllm import LLM, SamplingParams


def main():
    llm = LLM(model="facebook/opt-125m")

    prompt = "Once upon a time in a land far away,"

    # Strategy 1: Greedy decoding (deterministic)
    greedy = SamplingParams(temperature=0.0, max_tokens=64)

    # Strategy 2: Low temperature (focused but not greedy)
    low_temp = SamplingParams(temperature=0.3, top_p=0.9, max_tokens=64)

    # Strategy 3: High temperature (creative)
    high_temp = SamplingParams(temperature=1.2, top_p=0.95, max_tokens=64)

    # Strategy 4: Top-k sampling
    top_k = SamplingParams(temperature=0.8, top_k=50, max_tokens=64)

    # Strategy 5: With repetition penalty
    no_repeat = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        repetition_penalty=1.2,
        max_tokens=64,
    )

    strategies = {
        "Greedy (temp=0.0)": greedy,
        "Low temp (temp=0.3)": low_temp,
        "High temp (temp=1.2)": high_temp,
        "Top-k (k=50)": top_k,
        "Repetition penalty (1.2)": no_repeat,
    }

    print(f"Prompt: {prompt!r}\n")
    print("=" * 70)

    for name, params in strategies.items():
        outputs = llm.generate([prompt], params)
        text = outputs[0].outputs[0].text
        print(f"\n[{name}]")
        print(f"  {text!r}")
        print("-" * 70)


if __name__ == "__main__":
    main()
