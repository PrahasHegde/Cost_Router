#Qwen3-0.6B provides a very small local model suitable for our "cheap" simulation, while Qwen3-4B gives us the larger route. Both model cards document Transformers usage.

import time

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from app.config import settings


class LocalGenerator:

    def __init__(self):
        self.models = {}
        self.tokenizers = {}

    def _load(self, model_name: str):
        if model_name not in self.models:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name
            )

            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
            )

            self.tokenizers[model_name] = tokenizer
            self.models[model_name] = model

        return (
            self.tokenizers[model_name],
            self.models[model_name],
        )

    def generate(
        self,
        query: str,
        documents: list,
        route: str,
    ):
        # 1. Combine all chunk texts into one context block
        context = "\n\n".join([doc["document"] for doc in documents])
        
        # 2. Pick the correct model and token limit based on the route
        if route == "large":
            model_name = settings.large_model
            max_tokens = settings.large_max_tokens
        else:
            model_name = settings.small_model
            max_tokens = settings.small_max_tokens

        tokenizer, model = self._load(model_name)

        prompt = f"""
You are a helpful enterprise assistant.

Answer the question using only the provided context.

Context:
{context}

Question:
{query}

Answer:
"""

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
        ).to(model.device)

        start = time.perf_counter()

        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
        )

        latency = (
            time.perf_counter() - start
        ) * 1000

        generated = outputs[0][
            inputs["input_ids"].shape[1]:
        ]

        answer = tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )

        return {
            "answer": answer.strip(),
            "latency_ms": latency,
            "input_tokens": inputs["input_ids"].shape[1],
            "output_tokens": len(generated),
            "model": model_name,
        }


generator = LocalGenerator()