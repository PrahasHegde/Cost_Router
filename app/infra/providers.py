"""Model access. The rest of the app only knows about tiers, not vendors."""

import re
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass

import httpx

from app.config import settings

# Worth another try: overload, or a backend that is just restarting.
RETRY_STATUS = {429, 502, 503, 504}
RETRY_DELAYS = (0.5, 1.5)
EMBEDDING_CACHE_SIZE = 2048  # about 8 MB at 1,024 dimensions


class ProviderError(RuntimeError):
    """A model backend is unreachable or returned something unusable."""


@dataclass
class Generation:
    answer: str
    input_tokens: int
    output_tokens: int
    model: str
    tier: str
    truncated: bool = False  # cut off by the token limit
    # Log probability of each answer token; empty if the backend has none.
    logprobs: tuple[float, ...] = ()


class ModelProvider:
    def __init__(self):
        self.http = httpx.Client(
            timeout=httpx.Timeout(settings.generation_timeout_seconds, connect=5)
        )
        self._embeddings: OrderedDict[str, array] = OrderedDict()
        self._embeddings_lock = threading.Lock()

    def _post(self, url: str, body: dict, headers: dict | None = None) -> dict:
        for delay in (*RETRY_DELAYS, None):
            try:
                response = self.http.post(url, json=body, headers=headers)
            except (httpx.ConnectError, httpx.RemoteProtocolError) as exc:
                if delay is None:
                    raise ProviderError(f"{url} is unreachable: {exc!r}") from exc
            except httpx.HTTPError as exc:  # timeouts are not worth repeating
                raise ProviderError(f"{url} failed: {exc!r}") from exc
            else:
                if delay is None or response.status_code not in RETRY_STATUS:
                    break
            time.sleep(delay)
        try:
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"{url} returned {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except ValueError as exc:
            raise ProviderError(f"{url} did not return JSON") from exc

    # --- Health ----------------------------------------------------------
    def missing_models(self) -> list[str]:
        """Ollama models that are configured but not pulled."""
        needed = {settings.embedding_model}
        if settings.small_provider == "ollama":
            needed.add(settings.small_model)
        if settings.large_provider == "ollama":
            needed.add(settings.large_model)
        try:
            response = self.http.get(f"{settings.ollama_url}/api/tags", timeout=3)
            response.raise_for_status()
            available = {m["name"] for m in response.json()["models"]}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise ProviderError(f"Ollama is unreachable: {exc!r}") from exc
        return sorted(
            m for m in needed if m not in available and f"{m}:latest" not in available
        )

    # --- Embeddings ------------------------------------------------------
    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = self._post(
            f"{settings.ollama_url}/api/embed",
            {
                "model": settings.embedding_model,
                "input": texts,
                "keep_alive": settings.ollama_keep_alive,
                "options": {"num_gpu": 0} if settings.embedding_on_cpu else {},
            },
        )
        vectors = data.get("embeddings") or []
        if len(vectors) != len(texts):
            raise ProviderError("embedding backend returned the wrong number of vectors")
        if len(vectors[0]) != settings.embedding_dimension:
            raise ProviderError(
                f"{settings.embedding_model} produces {len(vectors[0])}-dimensional "
                f"vectors but EMBEDDING_DIMENSION is {settings.embedding_dimension}"
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Like embed() for one text, remembering recent ones."""
        with self._embeddings_lock:
            if text in self._embeddings:
                self._embeddings.move_to_end(text)
                return self._embeddings[text].tolist()
        vector = self.embed([text])[0]
        with self._embeddings_lock:
            self._embeddings[text] = array("f", vector)
            if len(self._embeddings) > EMBEDDING_CACHE_SIZE:
                self._embeddings.popitem(last=False)
        return vector

    # --- Generation ------------------------------------------------------
    def generate(
        self, tier: str, system: str, user: str, max_tokens: int | None = None
    ) -> Generation:
        large = tier == "large"
        model = settings.large_model if large else settings.small_model
        provider = settings.large_provider if large else settings.small_provider
        if max_tokens is None:
            max_tokens = settings.large_max_tokens if large else settings.small_max_tokens
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        call = self._ollama if provider == "ollama" else self._openai
        answer, input_tokens, output_tokens, truncated, logprobs = call(
            model, messages, max_tokens, tier
        )
        # Some reasoning models leak their scratchpad into the answer.
        answer = re.sub(r"<think>.*?(</think>|$)", "", answer, flags=re.S).strip()
        if not answer:
            raise ProviderError(f"{model} returned an empty answer")
        return Generation(
            answer,
            input_tokens,
            output_tokens,
            model,
            tier,
            truncated,
            tuple(float(entry["logprob"]) for entry in logprobs or ()),
        )

    def _ollama(self, model, messages, max_tokens, tier):
        options = {
            "num_predict": max_tokens,
            "num_ctx": settings.ollama_context_tokens,
            "temperature": 0,
        }
        if tier == "large" and settings.large_gpu_layers >= 0:
            options["num_gpu"] = settings.large_gpu_layers
        data = self._post(
            f"{settings.ollama_url}/api/chat",
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "logprobs": True,
                "keep_alive": settings.ollama_keep_alive,
                "options": options,
            },
        )
        return (
            (data.get("message") or {}).get("content") or "",
            int(data.get("prompt_eval_count") or 0),
            int(data.get("eval_count") or 0),
            data.get("done_reason") == "length",
            data.get("logprobs"),
        )

    def _openai(self, model, messages, max_tokens, tier):
        data = self._post(
            f"{settings.openai_base_url.rstrip('/')}/chat/completions",
            {
                "model": model,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                "logprobs": settings.openai_logprobs,
            },
            {"Authorization": f"Bearer {settings.openai_api_key}"},
        )
        try:
            choice = data["choices"][0]
            answer = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("malformed chat completion response") from exc
        usage = data.get("usage") or {}
        return (
            answer,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            choice.get("finish_reason") == "length",
            (choice.get("logprobs") or {}).get("content"),
        )


provider = ModelProvider()
