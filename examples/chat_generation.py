#!/usr/bin/env python3
"""
Example: chat-style generation with vLLM.

Uses LLM.chat() which automatically applies the model's chat template
to format conversation messages into the expected prompt format.
"""

from vllm import LLM, SamplingParams


def main():
    # Initialize engine with a chat model
    llm = LLM(model="facebook/opt-125m")
    sampling_params = SamplingParams(temperature=0.7, max_tokens=256)

    # Define a conversation
    conversation = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello! Can you tell me about vLLM?"},
    ]

    # Run chat generation
    outputs = llm.chat([conversation], sampling_params, use_tqdm=False)

    # Display the response
    response = outputs[0].outputs[0].text
    print(f"Assistant: {response}")

    # Batch chat - run multiple conversations at once
    conversations = [
        [{"role": "user", "content": "What is Python?"}],
        [{"role": "user", "content": "What is machine learning?"}],
        [{"role": "user", "content": "What is an API?"}],
    ]
    outputs = llm.chat(conversations, sampling_params, use_tqdm=True)

    print("\nBatch Chat Outputs:")
    print("-" * 60)
    for conv, output in zip(conversations, outputs):
        question = conv[-1]["content"]
        answer = output.outputs[0].text
        print(f"Q: {question}")
        print(f"A: {answer}")
        print("-" * 60)


if __name__ == "__main__":
    main()
