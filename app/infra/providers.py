"""Model access. The rest of the app only knows about tiers, not vendors."""

import logging
import os
import re
import threading
import time
from array import array
from collections import OrderedDict
from dataclasses import dataclass

import httpx

from app.config import settings

log = logging.getLogger(__name__)

# Worth another try: overload, or a backend that is just restarting.
RETRY_STATUS = {429, 502, 503, 504}
RETRY_DELAYS = (0.5, 1.5)
# Seconds. Groq's free tier allows 10 requests a minute, so 6 is a common wait.
# A longer rate limit is reported, not sat out.
MAX_RETRY_WAIT = 8
TYPOGRAPHY = str.maketrans({"\u2010": "-", "\u2011": "-", "\u00a0": " ", "\u202f": " "})
EMBEDDING_CACHE_SIZE = 2048  # about 3 MB at 384 dimensions
# Tokens added to the limit of models that think before they answer. Their
# thinking counts against the limit and would otherwise leave no room.
REASONING_ALLOWANCE = 768


class ProviderError(RuntimeError):
    """A model backend is unreachable or returned something unusable."""


class RateLimitedError(ProviderError):
    """The provider's own limit is used up for longer than we want to wait."""

    def __init__(self, message: str, retry_after: float):
        super().__init__(message)
        self.retry_after = retry_after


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
    # Also "general" (the model's own knowledge), "web", or "search": the answer is
    # not an answer but what to look up on the web.
    basis: str = "documents"


def _seconds(value: str | None) -> float:
    try:
        return max(0.0, float(value or 0))
    except ValueError:  # an HTTP date, which none of the supported APIs send
        return 0.0


class ModelProvider:
    def __init__(self):
        self.http = httpx.Client(
            timeout=httpx.Timeout(settings.generation_timeout_seconds, connect=5)
        )
        self._embeddings: OrderedDict[str, array] = OrderedDict()
        self._embeddings_lock = threading.Lock()
        # Models whose limit is used up, and until when (monotonic clock).
        self._limited: dict[tuple[str, str], float] = {}
        self._embedder = None
        self._embedder_lock = threading.Lock()

    def _post(self, url: str, body: dict, headers: dict | None = None) -> dict:
        for delay in (*RETRY_DELAYS, None):
            try:
                response = self.http.post(url, json=body, headers=headers)
            except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
                # Includes idle connections that the other side has closed.
                if delay is None:
                    raise ProviderError(f"{url} is unreachable: {exc!r}") from exc
            except httpx.HTTPError as exc:  # timeouts are not worth repeating
                raise ProviderError(f"{url} failed: {exc!r}") from exc
            else:
                if response.status_code == 429:
                    wait = _seconds(response.headers.get("retry-after"))
                    if delay is None or wait > MAX_RETRY_WAIT:
                        raise RateLimitedError(f"{url} is rate limited", wait or 60)
                    delay = max(delay, wait)
                elif delay is None or response.status_code not in RETRY_STATUS:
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
        """Configured models that their provider does not have."""
        needed = [
            (settings.small_provider, settings.small_model),
            (settings.large_provider, settings.large_model),
            (settings.embedding_provider, settings.embedding_model),
        ]
        providers = {provider for provider, _ in needed}
        available = set()
        if "groq" in providers:
            available |= self._groq_models()
        if "ollama" in providers:
            available |= self._ollama_models()
        if "local" in providers:
            self.local_embedder()
        return sorted(
            model
            for provider, model in needed
            if provider in ("groq", "ollama")
            and not {model, f"{model}:latest"} & available
        )

    def _groq_models(self) -> set[str]:
        if not settings.groq_api_key:
            raise ProviderError("GROQ_API_KEY is not set")
        try:
            response = self.http.get(
                f"{settings.groq_base_url}/models",
                headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                timeout=5,
            )
            if response.status_code == 401:
                raise ProviderError("Groq rejected GROQ_API_KEY")
            response.raise_for_status()
            return {m["id"] for m in response.json()["data"]}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise ProviderError(f"Groq is unreachable: {exc!r}") from exc

    def _ollama_models(self) -> set[str]:
        try:
            response = self.http.get(f"{settings.ollama_url}/api/tags", timeout=3)
            response.raise_for_status()
            return {m["name"] for m in response.json()["models"]}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise ProviderError(f"Ollama is unreachable: {exc!r}") from exc

    # --- Embeddings ------------------------------------------------------
    def local_embedder(self):
        """The in-process embedding model, downloaded and loaded on first use."""
        with self._embedder_lock:
            if self._embedder is None:
                # Imported here because Ollama users do not need it.
                from fastembed import TextEmbedding

                try:
                    self._embedder = TextEmbedding(
                        settings.embedding_model,
                        cache_dir=settings.embedding_cache_dir,
                        threads=min(4, os.cpu_count() or 1),
                    )
                except Exception as exc:
                    raise ProviderError(
                        f"could not load {settings.embedding_model}: {exc!r}"
                    ) from exc
            return self._embedder

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if settings.embedding_provider == "local":
            vectors = [v.tolist() for v in self.local_embedder().embed(texts)]
        else:
            vectors = self._ollama_embed(texts)
        if len(vectors) != len(texts):
            raise ProviderError("embedding backend returned the wrong number of vectors")
        if len(vectors[0]) != settings.embedding_dimension:
            raise ProviderError(
                f"{settings.embedding_model} produces {len(vectors[0])}-dimensional "
                f"vectors but EMBEDDING_DIMENSION is {settings.embedding_dimension}"
            )
        return vectors

    def _ollama_embed(self, texts: list[str]) -> list[list[float]]:
        data = self._post(
            f"{settings.ollama_url}/api/embed",
            {
                "model": settings.embedding_model,
                "input": texts,
                "keep_alive": settings.ollama_keep_alive,
                "options": {"num_gpu": 0} if settings.embedding_on_cpu else {},
            },
        )
        return data.get("embeddings") or []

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
        try:
            return self._generate(provider, model, tier, messages, max_tokens)
        except ProviderError as exc:
            backup = (settings.backup_provider, settings.backup_model)
            if provider == "ollama" or not backup[1] or backup == (provider, model):
                raise
            log.warning("%s failed, using the backup model: %s", model, exc)
            try:
                return self._generate(*backup, tier, messages, max_tokens)
            except RateLimitedError as second:
                if isinstance(exc, RateLimitedError) and second.retry_after < exc.retry_after:
                    raise second from exc
                raise exc from second
            except ProviderError as second:
                raise exc from second

    def _generate(self, provider, model, tier, messages, max_tokens) -> Generation:
        """One model, not asked again while its limit is known to be used up."""
        wait = self._limited.get((provider, model), 0) - time.monotonic()
        if wait > 0:
            raise RateLimitedError(f"{model} is rate limited", wait)
        try:
            return self._call(provider, model, tier, messages, max_tokens)
        except RateLimitedError as exc:
            self._limited[provider, model] = time.monotonic() + exc.retry_after
            raise

    def _call(self, provider, model, tier, messages, max_tokens) -> Generation:
        call = {"groq": self._groq, "ollama": self._ollama, "openai": self._openai}[
            provider
        ]
        answer, input_tokens, output_tokens, truncated, logprobs = call(
            model, messages, max_tokens, tier
        )
        # Some reasoning models leak their scratchpad into the answer.
        answer = re.sub(r"<think>.*?(</think>|$)", "", answer, flags=re.S).strip()
        # gpt-oss likes typographic hyphens and spaces, which would hide words and
        # figures from the quality checks.
        answer = answer.translate(TYPOGRAPHY)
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

    def _groq(self, model, messages, max_tokens, tier):
        if not settings.groq_api_key:
            raise ProviderError("GROQ_API_KEY is not set")
        # Groq rejects requests that mention logprobs.
        return self._chat(
            settings.groq_base_url, settings.groq_api_key, model, messages,
            max_tokens, {"temperature": 0},
        )

    def _openai(self, model, messages, max_tokens, tier):
        return self._chat(
            settings.openai_base_url, settings.openai_api_key, model, messages,
            max_tokens, {"logprobs": settings.openai_logprobs},
        )

    def _chat(self, base_url, api_key, model, messages, max_tokens, extra):
        """Call an API that is compatible with OpenAI's chat completions."""
        if "gpt-oss" in model:
            max_tokens += REASONING_ALLOWANCE
            extra = {**extra, "reasoning_effort": settings.reasoning_effort}
        elif "qwen3" in model and base_url == settings.groq_base_url:
            extra = {**extra, "reasoning_effort": "none"}
        data = self._post(
            f"{base_url.rstrip('/')}/chat/completions",
            {
                "model": model,
                "messages": messages,
                "max_completion_tokens": max_tokens,
                **extra,
            },
            {"Authorization": f"Bearer {api_key}"},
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
