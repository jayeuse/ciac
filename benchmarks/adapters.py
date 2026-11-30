"""Local model and embedding adapters for the Stage 3 benchmark."""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class GenerationMetrics:
    """Single generation response with token counts and prefill/TTFT timing."""

    text: str
    prompt_tokens: int
    generation_tokens: int
    ttft_ms: float
    total_ms: float
    cached_prefix_tokens: int = 0


class LLMBackend(Protocol):
    """Minimal synchronous generation interface across local MLX and HTTP backends."""

    @property
    def model_id(self) -> str: ...

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        static_prefix: str = "",
        max_tokens: int = 48,
    ) -> GenerationMetrics: ...


class FastEmbedder:
    """Synchronous ciac.protocols.Embedder backed by fastembed ONNX models."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self._model_id = model_name
        self._embedder = TextEmbedding(model_name=model_name)

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed_query(self, text: str) -> Sequence[float]:
        vectors = list(self._embedder.embed([text]))
        return [float(x) for x in vectors[0]]

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if not texts:
            return []
        return [[float(x) for x in vec] for vec in self._embedder.embed(list(texts))]


class MLXBackend:
    """In-process Apple Silicon MLX backend with optional static-prefix KV caching."""

    def __init__(
        self,
        model_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        *,
        enable_prefix_cache: bool = True,
    ) -> None:
        from mlx_lm import load

        self._model_id = model_id
        self._enable_prefix_cache = enable_prefix_cache
        loaded = load(model_id)
        self._model: Any = loaded[0]
        self._tokenizer: Any = loaded[1]
        self._prefix_caches: dict[str, tuple[list[Any], int]] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    def _render_chat_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            rendered = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return str(rendered)

    def _render_system_prefix(self, system_prompt: str) -> str:
        sentinel = "__CIAC_USER_BOUNDARY__"
        rendered = self._render_chat_prompt(system_prompt, sentinel)
        user_marker = f"<|im_start|>user\n{sentinel}"
        idx = rendered.find(user_marker)
        if idx > 0:
            return rendered[:idx]
        idx_fallback = rendered.find(sentinel)
        return rendered[:idx_fallback] if idx_fallback > 0 else ""

    def _get_or_build_prefix_cache(self, system_prompt: str) -> tuple[list[Any], int, str] | None:
        if not self._enable_prefix_cache:
            return None
        prefix_text = self._render_system_prefix(system_prompt)
        if not prefix_text:
            return None
        cached = self._prefix_caches.get(prefix_text)
        if cached is not None:
            base_cache, prefix_len = cached
            return copy.deepcopy(base_cache), prefix_len, prefix_text

        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import make_prompt_cache

        prefix_ids = list(self._tokenizer.encode(prefix_text))
        base_cache = make_prompt_cache(self._model)
        for _ in generate_step(
            mx.array(prefix_ids), self._model, max_tokens=0, prompt_cache=base_cache
        ):
            pass
        mx.eval([c.state for c in base_cache])
        self._prefix_caches[prefix_text] = (base_cache, len(prefix_ids))
        return copy.deepcopy(base_cache), len(prefix_ids), prefix_text

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        static_prefix: str = "",
        max_tokens: int = 48,
    ) -> GenerationMetrics:
        from mlx_lm import stream_generate

        full_rendered = self._render_chat_prompt(system_prompt, user_prompt)
        prompt_arg: str | list[int] = full_rendered
        prompt_cache: list[Any] | None = None
        cached_prefix_tokens = 0

        if static_prefix:
            cache_entry = self._get_or_build_prefix_cache(system_prompt)
            if cache_entry is not None:
                prompt_cache, cached_prefix_tokens, prefix_text = cache_entry
                if full_rendered.startswith(prefix_text):
                    suffix_text = full_rendered[len(prefix_text) :]
                    prompt_arg = list(
                        self._tokenizer.encode(suffix_text, add_special_tokens=False)
                    )
                else:
                    prompt_cache = None
                    cached_prefix_tokens = 0

        start = time.perf_counter()
        first_token_at: float | None = None
        chunks: list[str] = []
        last_prompt_tokens = 0
        last_gen_tokens = 0

        kwargs: dict[str, Any] = {"max_tokens": max_tokens}
        if prompt_cache is not None:
            kwargs["prompt_cache"] = prompt_cache

        for resp in stream_generate(self._model, self._tokenizer, prompt=prompt_arg, **kwargs):
            if first_token_at is None:
                first_token_at = time.perf_counter()
            chunks.append(resp.text)
            last_prompt_tokens = int(resp.prompt_tokens)
            last_gen_tokens = int(resp.generation_tokens)

        end = time.perf_counter()
        ttft_ms = ((first_token_at if first_token_at is not None else end) - start) * 1000.0
        total_ms = (end - start) * 1000.0
        logical_prompt_tokens = cached_prefix_tokens + last_prompt_tokens

        return GenerationMetrics(
            text="".join(chunks).strip(),
            prompt_tokens=logical_prompt_tokens,
            generation_tokens=last_gen_tokens,
            ttft_ms=ttft_ms,
            total_ms=total_ms,
            cached_prefix_tokens=cached_prefix_tokens,
        )


class OpenAICompatibleBackend:
    """HTTP streaming SSE backend for llama-server / Ollama / OpenAI-compatible servers."""

    def __init__(
        self,
        model_id: str,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "local",
        timeout_seconds: float = 120.0,
    ) -> None:
        import httpx

        self._model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._client: Any = httpx.Client(
            base_url=self._base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_seconds,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        static_prefix: str = "",
        max_tokens: int = 48,
    ) -> GenerationMetrics:
        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        start = time.perf_counter()
        first_token_at: float | None = None
        chunks: list[str] = []
        prompt_tokens = 0
        gen_tokens = 0

        with self._client.stream("POST", "/chat/completions", json=payload) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                event = json.loads(data_str)
                usage = event.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    gen_tokens = int(usage.get("completion_tokens", gen_tokens))
                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        chunks.append(str(content))

        end = time.perf_counter()
        ttft_ms = ((first_token_at if first_token_at is not None else end) - start) * 1000.0
        total_ms = (end - start) * 1000.0
        return GenerationMetrics(
            text="".join(chunks).strip(),
            prompt_tokens=prompt_tokens,
            generation_tokens=gen_tokens or len("".join(chunks).split()),
            ttft_ms=ttft_ms,
            total_ms=total_ms,
        )

    def close(self) -> None:
        self._client.close()
