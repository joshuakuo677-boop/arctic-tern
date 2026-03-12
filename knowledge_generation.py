from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


LOCAL_LLM_PROVIDERS = {"ollama", "local", "local_ollama"}
_raw_stream_retry_count = str(
    os.environ.get(
        "POH_ZHIPU_STREAM_MAX_RETRIES",
        os.environ.get("POH_LLM_REQUEST_MAX_RETRIES", "4"),
    )
).strip()
try:
    ZHIPU_STREAM_MAX_RETRIES = max(1, int(_raw_stream_retry_count))
except ValueError:
    ZHIPU_STREAM_MAX_RETRIES = 4
_raw_stream_backoff_seconds = str(
    os.environ.get(
        "POH_ZHIPU_STREAM_BACKOFF_SECONDS",
        os.environ.get("POH_LLM_REQUEST_BACKOFF_SECONDS", "3"),
    )
).strip()
try:
    ZHIPU_STREAM_BACKOFF_SECONDS = max(0.0, float(_raw_stream_backoff_seconds))
except ValueError:
    ZHIPU_STREAM_BACKOFF_SECONDS = 3.0
ZHIPU_TRUST_ENV = str(os.environ.get("POH_ZHIPU_TRUST_ENV", "false")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
CLOUD_MAX_CONCURRENCY = 3
_CLOUD_REQUEST_SEMAPHORE = threading.BoundedSemaphore(CLOUD_MAX_CONCURRENCY)


@contextmanager
def cloud_request_slot():
    # Limit process-wide cloud API concurrency to reduce 429 bursts across sessions.
    _CLOUD_REQUEST_SEMAPHORE.acquire()
    try:
        yield
    finally:
        _CLOUD_REQUEST_SEMAPHORE.release()


class UnifiedLLMBackend:
    def __init__(
        self,
        *,
        api_key: str | None,
        chat_provider: str = "zhipu",
        chat_model: str = "glm-5",
        embedding_provider: str | None = "ollama",
        embedding_model: str | None = "bge-m3",
        ollama_base_url: str = "http://localhost:11434",
        embedding_batch_size: int | None = None,
    ) -> None:
        self.api_key = str(api_key or "").strip()
        self.chat_provider = self.normalize_provider(chat_provider, default="ollama")
        self.chat_model = self.normalize_chat_model(chat_model)
        self.embedding_provider = self.normalize_provider(embedding_provider, default="ollama")
        self.embedding_model = str(embedding_model or "").strip()
        self.ollama_base_url = str(ollama_base_url or "http://localhost:11434").strip().rstrip("/")
        default_batch_size = (
            16 if self.embedding_provider in LOCAL_LLM_PROVIDERS else 64
        )
        self.embedding_batch_size = max(1, int(embedding_batch_size or default_batch_size))
        self._cloud_client = None

        needs_cloud = (
            self.chat_provider not in LOCAL_LLM_PROVIDERS
            or self.embedding_provider not in LOCAL_LLM_PROVIDERS
        )
        if needs_cloud:
            if not self.api_key:
                raise ValueError("ZHIPU_API_KEY is required when using Zhipu chat or embeddings")
            self._cloud_client = self._build_zhipu_client(self.api_key)

    @staticmethod
    def normalize_provider(value: str | None, *, default: str) -> str:
        text = str(value or "").strip().lower()
        return text or default

    @staticmethod
    def normalize_chat_model(model: str | None) -> str:
        value = str(model or "").strip()
        if not value:
            return "glm-5"
        lowered = value.lower()
        alias_map = {
            "glm_5llm": "glm-5",
            "glm-5llm": "glm-5",
            "glm_5": "glm-5",
            "glm_4_7_flash": "glm-4.7-flash",
            "glm-4-7-flash": "glm-4.7-flash",
            "glm_4_7": "glm-4.7",
            "glm-4-7": "glm-4.7",
        }
        if lowered in alias_map:
            return alias_map[lowered]
        if lowered.startswith("glm"):
            return lowered
        return value

    @staticmethod
    def _read_field(obj: Any, name: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(name, default)
        return getattr(obj, name, default)

    @staticmethod
    def parse_json_payload(content: str) -> dict[str, Any]:
        text = str(content or "").strip()
        if not text:
            raise ValueError("Empty response content")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start : end + 1])
            raise

    @staticmethod
    def response_format_not_supported(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "response_format",
                "json_object",
                "not support",
                "unsupported",
                "invalid_parameter",
                "extra_forbidden",
            )
        )

    @staticmethod
    def is_rate_limit_error(exc: Exception | str) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "429",
                "rate limit",
                "apireachlimiterror",
                "reach limit",
                "达到速率限制",
                "请求频率",
                '"code":"1302"',
                "'1302'",
            )
        )

    @staticmethod
    def _build_zhipu_client(api_key: str):
        try:
            from zai import ZhipuAiClient
            import httpx

            return ZhipuAiClient(
                api_key=api_key,
                http_client=httpx.Client(trust_env=ZHIPU_TRUST_ENV),
            )
        except ImportError:
            from zhipuai import ZhipuAI

            return ZhipuAI(api_key=api_key)

    @staticmethod
    def _urlopen_without_proxy(request: urllib.request.Request, timeout: float):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        response_format_json: bool = False,
        max_tokens: int | None = None,
        timeout: float | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> str:
        if self.chat_provider in LOCAL_LLM_PROVIDERS:
            return self._chat_with_ollama(
                messages,
                temperature=temperature,
                response_format_json=response_format_json,
                max_tokens=max_tokens,
                timeout=timeout,
            )
        return self._chat_with_zhipu(
            messages,
            temperature=temperature,
            response_format_json=response_format_json,
            max_tokens=max_tokens,
            timeout=timeout,
            thinking=thinking,
        )

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        response_format_json: bool = False,
        max_tokens: int | None = None,
        timeout: float | None = None,
        thinking: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        if self.chat_provider in LOCAL_LLM_PROVIDERS:
            yield from self._stream_chat_with_ollama(
                messages,
                temperature=temperature,
                response_format_json=response_format_json,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            return
        yield from self._stream_chat_with_zhipu(
            messages,
            temperature=temperature,
            response_format_json=response_format_json,
            max_tokens=max_tokens,
            timeout=timeout,
            thinking=thinking,
        )

    def _chat_with_zhipu(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        response_format_json: bool,
        max_tokens: int | None,
        timeout: float | None,
        thinking: dict[str, Any] | None,
    ) -> str:
        if self._cloud_client is None:
            raise RuntimeError("Zhipu client is not initialized")
        request_modes = [True, False] if response_format_json else [False]
        last_exc: Exception | None = None
        for use_response_format in request_modes:
            request_kwargs: dict[str, Any] = {
                "model": self.chat_model,
                "messages": messages,
                "temperature": temperature,
            }
            if timeout:
                request_kwargs["timeout"] = timeout
            if max_tokens:
                request_kwargs["max_tokens"] = max_tokens
            if thinking is not None:
                request_kwargs["thinking"] = thinking
            if use_response_format:
                request_kwargs["response_format"] = {"type": "json_object"}
            try:
                with cloud_request_slot():
                    response = self._cloud_client.chat.completions.create(**request_kwargs)
                return str(response.choices[0].message.content or "").strip()
            except Exception as exc:
                last_exc = exc
                if use_response_format and self.response_format_not_supported(exc):
                    continue
                raise
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Zhipu chat failed without an explicit exception")

    def _chat_with_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        response_format_json: bool,
        max_tokens: int | None,
        timeout: float | None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
            },
        }
        if self.chat_model.startswith("gpt-oss"):
            payload["think"] = True
            if OLLAMA_THINK_LEVEL:
                payload["think_level"] = OLLAMA_THINK_LEVEL
        if response_format_json:
            payload["format"] = "json"
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        request = urllib.request.Request(
            url=f"{self.ollama_base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or 120) as response:
                body = response.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama chat request failed: {exc}. "
                f"base_url={self.ollama_base_url}, model={self.chat_model}"
            ) from exc
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Ollama chat response is not valid JSON") from exc
        message = payload.get("message")
        if isinstance(message, dict):
            content = str(message.get("content") or "").strip()
            if content:
                return content
        raise RuntimeError("Ollama chat response does not include assistant content")

    @staticmethod
    def _extract_stream_text(choice: dict[str, Any]) -> str:
        delta = UnifiedLLMBackend._read_field(choice, "delta")
        if delta is not None:
            content = UnifiedLLMBackend._read_field(delta, "content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, dict):
                        text = item.get("text")
                        if isinstance(text, str) and text:
                            parts.append(text)
                    elif isinstance(item, str) and item:
                        parts.append(item)
                if parts:
                    return "".join(parts)
        message = UnifiedLLMBackend._read_field(choice, "message")
        if message is not None:
            content = UnifiedLLMBackend._read_field(message, "content")
            if isinstance(content, str):
                return content
        content = UnifiedLLMBackend._read_field(choice, "content")
        return content if isinstance(content, str) else ""

    def _stream_chat_with_zhipu(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        response_format_json: bool,
        max_tokens: int | None,
        timeout: float | None,
        thinking: dict[str, Any] | None,
    ) -> Iterator[str]:
        if not self.api_key:
            raise RuntimeError("Zhipu API key is not initialized")
        if self._cloud_client is None:
            raise RuntimeError("Zhipu client is not initialized")
        sdk_error: Exception | None = None
        for attempt in range(ZHIPU_STREAM_MAX_RETRIES):
            request_kwargs: dict[str, Any] = {
                "model": self.chat_model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
            }
            if max_tokens:
                request_kwargs["max_tokens"] = max_tokens
            if thinking is not None:
                request_kwargs["thinking"] = thinking
            if response_format_json:
                request_kwargs["response_format"] = {"type": "json_object"}
            try:
                if timeout:
                    request_kwargs["timeout"] = timeout
                with cloud_request_slot():
                    response = self._cloud_client.chat.completions.create(**request_kwargs)
                    for chunk in response:
                        choices = self._read_field(chunk, "choices", [])
                        if not isinstance(choices, list):
                            continue
                        for choice in choices:
                            text = self._extract_stream_text(choice)
                            if text:
                                yield text
                return
            except Exception as sdk_exc:
                sdk_error = sdk_exc
                if self.is_rate_limit_error(sdk_exc) and attempt + 1 < ZHIPU_STREAM_MAX_RETRIES:
                    if ZHIPU_STREAM_BACKOFF_SECONDS > 0:
                        time.sleep(ZHIPU_STREAM_BACKOFF_SECONDS * (attempt + 1))
                    continue
                break

        if sdk_error is not None and self.is_rate_limit_error(sdk_error):
            raise RuntimeError(
                "Zhipu streaming chat request failed: "
                f"sdk_error={sdk_error!r}; retries={ZHIPU_STREAM_MAX_RETRIES}; "
                f"backoff_seconds={ZHIPU_STREAM_BACKOFF_SECONDS}; model={self.chat_model}"
            ) from sdk_error

        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if thinking is not None:
            payload["thinking"] = thinking
        if response_format_json:
            payload["response_format"] = {"type": "json_object"}
        request = urllib.request.Request(
            url="https://open.bigmodel.cn/api/paas/v4/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with cloud_request_slot():
                with self._urlopen_without_proxy(request, timeout=timeout or 300) as response:
                    for raw_line in response:
                        line = raw_line.decode("utf-8").strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if not data or data == "[DONE]":
                            continue
                        try:
                            payload = json.loads(data)
                        except json.JSONDecodeError:
                            continue
                        choices = payload.get("choices", [])
                        if not isinstance(choices, list):
                            continue
                        for choice in choices:
                            if not isinstance(choice, dict):
                                continue
                            text = self._extract_stream_text(choice)
                            if text:
                                yield text
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                body = ""
            detail = body or str(exc.reason or exc) or repr(exc)
            raise RuntimeError(
                "Zhipu streaming chat request failed: "
                f"sdk_error={sdk_error!r}; http_status={exc.code}; detail={detail}; model={self.chat_model}"
            ) from exc
        except urllib.error.URLError as exc:
            detail = str(exc.reason or exc) or repr(exc)
            raise RuntimeError(
                "Zhipu streaming chat request failed: "
                f"sdk_error={sdk_error!r}; detail={detail}. model={self.chat_model}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "Zhipu streaming chat request failed: "
                f"sdk_error={sdk_error!r}; fallback_error={exc!r}. model={self.chat_model}"
            ) from exc

    def _stream_chat_with_ollama(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        response_format_json: bool,
        max_tokens: int | None,
        timeout: float | None,
    ) -> Iterator[str]:
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
            },
        }
        if self.chat_model.startswith("gpt-oss"):
            payload["think"] = True
            if OLLAMA_THINK_LEVEL:
                payload["think_level"] = OLLAMA_THINK_LEVEL
        if response_format_json:
            payload["format"] = "json"
        if max_tokens:
            payload["options"]["num_predict"] = max_tokens
        request = urllib.request.Request(
            url=f"{self.ollama_base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout or 300) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    message = payload.get("message")
                    if not isinstance(message, dict):
                        continue
                    content = str(message.get("content") or "")
                    if content:
                        yield content
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama streaming chat request failed: {exc}. "
                f"base_url={self.ollama_base_url}, model={self.chat_model}"
            ) from exc

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.asarray([], dtype="float32").reshape(0, 0)
        if self.embedding_provider in LOCAL_LLM_PROVIDERS:
            return self._embed_texts_with_ollama(texts)
        if self._cloud_client is None:
            raise RuntimeError("Zhipu client is not initialized for embeddings")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.embedding_batch_size):
            batch = texts[start : start + self.embedding_batch_size]
            with cloud_request_slot():
                response = self._cloud_client.embeddings.create(
                    model=self.embedding_model,
                    input=batch,
                )
            vectors.extend(item.embedding for item in response.data)
        return np.asarray(vectors, dtype="float32")

    def _embed_texts_with_ollama(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.embedding_batch_size):
            batch = texts[start : start + self.embedding_batch_size]
            request = urllib.request.Request(
                url=f"{self.ollama_base_url}/api/embed",
                data=json.dumps(
                    {
                        "model": self.embedding_model,
                        "input": batch,
                    },
                    ensure_ascii=False,
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    body = response.read().decode("utf-8")
            except urllib.error.URLError as exc:
                raise RuntimeError(
                    f"Ollama embedding request failed: {exc}. "
                    f"base_url={self.ollama_base_url}, model={self.embedding_model}"
                ) from exc
            try:
                payload = json.loads(body)
            except json.JSONDecodeError as exc:
                raise RuntimeError("Ollama embedding response is not valid JSON") from exc
            batch_vectors = self._extract_ollama_embeddings(payload)
            if len(batch_vectors) != len(batch):
                raise RuntimeError(
                    "Ollama embedding vector count mismatch: "
                    f"expected {len(batch)}, got {len(batch_vectors)}"
                )
            vectors.extend(batch_vectors)
        return np.asarray(vectors, dtype="float32")

    @staticmethod
    def _extract_ollama_embeddings(payload: dict[str, Any]) -> list[list[float]]:
        embeddings = payload.get("embeddings")
        if isinstance(embeddings, list):
            if not embeddings:
                return []
            if all(isinstance(value, (int, float)) for value in embeddings):
                return [[float(value) for value in embeddings]]
            if all(isinstance(value, list) for value in embeddings):
                rows: list[list[float]] = []
                for row in embeddings:
                    if not isinstance(row, list):
                        continue
                    rows.append([float(value) for value in row])
                return rows

        single_embedding = payload.get("embedding")
        if isinstance(single_embedding, list):
            return [[float(value) for value in single_embedding]]

        data_rows = payload.get("data")
        if isinstance(data_rows, list):
            rows: list[list[float]] = []
            for item in data_rows:
                if not isinstance(item, dict):
                    continue
                row = item.get("embedding")
                if isinstance(row, list):
                    rows.append([float(value) for value in row])
            if rows:
                return rows

        raise RuntimeError("Unable to parse embeddings from Ollama response payload")
def record_original_chunk_ids(record: dict[str, Any]) -> list[str]:
    values = record.get("original_chunk_ids", [])
    if isinstance(values, list):
        return [str(item).strip() for item in values if str(item).strip()]
    if isinstance(values, str) and values.strip():
        return [values.strip()]
    single = str(record.get("original_chunk_id", "")).strip()
    if single:
        return [single]
    fallback = record.get("source_chunk_id") or record.get("source_id")
    if isinstance(fallback, str) and fallback.strip():
        return [fallback.strip()]
    return []


def primary_chunk_id(record: dict[str, Any]) -> str | None:
    chunk_ids = record_original_chunk_ids(record)
    return chunk_ids[0] if chunk_ids else None


def chunk_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("chunk_id") or chunk.get("id") or "").strip()


def chunk_section_path(chunk: dict[str, Any]) -> str:
    value = chunk.get("section_path", "")
    if isinstance(value, list):
        return " > ".join(str(part).strip() for part in value if str(part).strip())
    return str(value or "").strip()


def entity_name(entity: dict[str, Any]) -> str:
    return str(entity.get("name") or entity.get("entity_name") or entity.get("entity_id") or "").strip()


def entity_type(entity: dict[str, Any], default: str = "entity") -> str:
    return str(entity.get("type") or entity.get("entity_type") or default).strip()


def entity_identity_key_from_parts(entity_type_value: str, entity_name_value: str) -> str:
    type_text = str(entity_type_value or "").strip()
    name_text = str(entity_name_value or "").strip()
    if not type_text or not name_text:
        return name_text or type_text
    return f"{type_text}||{name_text}"


def entity_identity_key(entity: dict[str, Any]) -> str:
    return entity_identity_key_from_parts(entity_type(entity), entity_name(entity))


def entity_description(entity: dict[str, Any]) -> str:
    return str(entity.get("description") or entity.get("entity_description") or "").strip()


def entity_aliases(entity: dict[str, Any]) -> list[str]:
    values = entity.get("aliases", [])
    if isinstance(values, list):
        return [str(item).strip() for item in values if str(item).strip()]
    text = str(values or "").strip()
    if not text:
        return []
    return [text]


def relationship_source(rel: dict[str, Any]) -> str:
    return str(rel.get("source") or rel.get("src_id") or rel.get("src") or "").strip()


def relationship_target(rel: dict[str, Any]) -> str:
    return str(rel.get("target") or rel.get("tgt_id") or rel.get("tgt") or "").strip()


def relationship_keywords(rel: dict[str, Any]) -> list[str]:
    value = rel.get("keywords", [])
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        text = str(rel.get("keyword", "")).strip()
    if not text:
        return []
    return [part.strip() for part in text.split(",") if part.strip()]


def relationship_description(rel: dict[str, Any]) -> str:
    return re.sub(r"\s+", " ", str(rel.get("description", "") or "").strip())


def build_entity_embedding_text(entity: dict[str, Any]) -> str:
    lines = [f"Entity: {entity_name(entity)}"]

    display_name = str(entity.get("step_label") or entity.get("display_name") or "").strip()
    if display_name:
        lines.append(f"Display Name: {display_name}")

    aliases = entity_aliases(entity)
    if aliases:
        lines.append("Aliases: " + ", ".join(aliases))

    lines.append(f"Type: {entity_type(entity)}")

    description = entity_description(entity)
    if description:
        lines.append(f"Description: {description}")

    route_type = str(entity.get("route_type", "")).strip()
    if route_type:
        lines.append(f"Route Type: {route_type}")

    template_type = str(entity.get("template_type", "")).strip()
    if template_type:
        lines.append(f"Template Type: {template_type}")

    scenario = str(entity.get("scenario", "")).strip()
    if scenario:
        lines.append(f"Scenario: {scenario}")

    precondition = str(entity.get("precondition", "")).strip()
    if precondition:
        lines.append(f"Precondition: {precondition}")

    target_object = str(entity.get("target_object", "")).strip()
    if target_object:
        lines.append(f"Target Object: {target_object}")

    expected_state = str(entity.get("expected_state", "")).strip()
    if expected_state:
        lines.append(f"Expected State: {expected_state}")

    step_text = str(entity.get("step_text", "")).strip()
    if step_text:
        lines.append(f"Step Text: {step_text}")

    condition_text = str(entity.get("condition_text", "")).strip()
    if condition_text:
        lines.append(f"Condition: {condition_text}")

    chunk_ids = record_original_chunk_ids(entity)
    if chunk_ids:
        lines.append("Original Chunk IDs: " + ", ".join(chunk_ids))

    return "\n".join(lines)


def build_entity_vector_record(entity: dict[str, Any]) -> dict[str, Any] | None:
    name = entity_name(entity)
    if not name:
        return None

    return {
        "item_id": entity_identity_key(entity),
        "item_type": "entity",
        "name": name,
        "entity_name": name,
        "entity_type": entity_type(entity),
        "aliases": entity_aliases(entity),
        "source_chunk_id": primary_chunk_id(entity),
        "route_type": entity.get("route_type"),
        "template_type": entity.get("template_type"),
        "embedding_text": build_entity_embedding_text(entity),
    }


def _collect_vector_records(
    items: Iterable[dict[str, Any]],
    builder: Callable[[dict[str, Any]], dict[str, Any] | None],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, str]] = set()

    for item in items:
        record = builder(item)
        if not record:
            continue
        key = (str(record.get("item_type", "")).strip(), str(record.get("item_id", "")).strip())
        if key in seen_ids:
            continue
        seen_ids.add(key)
        records.append(record)

    return records


def collect_entity_vector_records(extracted: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _collect_vector_records(extracted_entities(extracted), build_entity_vector_record)


def extracted_payloads(extracted: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    if isinstance(extracted, list):
        payloads: list[dict[str, Any]] = []
        for item in extracted:
            if not isinstance(item, dict):
                continue
            payload = item.get("payload")
            if isinstance(payload, dict):
                payloads.append(payload)
                continue
            if any(key in item for key in ("entities", "relations", "relationships")):
                payloads.append(item)
        return payloads

    if isinstance(extracted, dict):
        results = extracted.get("results")
        if isinstance(results, list):
            payloads = []
            for item in results:
                if not isinstance(item, dict):
                    continue
                payload = item.get("payload")
                if isinstance(payload, dict):
                    payloads.append(payload)
            return payloads
        if any(key in extracted for key in ("entities", "relations", "relationships")):
            return [extracted]

    return []


def extracted_entities(extracted: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    for payload in extracted_payloads(extracted):
        items = payload.get("entities", [])
        if not isinstance(items, list):
            continue
        entities.extend(item for item in items if isinstance(item, dict))
    return entities


def extracted_relationships(extracted: dict[str, Any] | list[dict[str, Any]]) -> list[dict[str, Any]]:
    relationships: list[dict[str, Any]] = []
    for payload in extracted_payloads(extracted):
        items = payload.get("relationships")
        if not isinstance(items, list):
            items = payload.get("relations", [])
        if not isinstance(items, list):
            continue
        relationships.extend(item for item in items if isinstance(item, dict))
    return relationships
HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
WARNING_PATTERN = re.compile(r"^(WARNING|CAUTION|NOTE|警告|注意|提示)[:：]?\s*", re.IGNORECASE)
ORDERED_STEP_PATTERN = re.compile(r"^(?:\d+[.)]\s+|[A-Z][.)]\s+|(?:Step|步骤)\s*\d+[:：.]?\s*)")
UNORDERED_STEP_PATTERN = re.compile(r"^(?:[-*•]\s+)")
TABLE_ROW_PATTERN = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEPARATOR_PATTERN = re.compile(r"^\s*\|?[\-: ]+\|[\-|: |]*$")
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？.!?])\s+")

EMBEDDING_TOKEN_LIMITS = {
    "bge-m3": 8192,
    "embedding-3": 8192,
    "text-embedding-3-large": 8191,
    "text-embedding-3-small": 8191,
}

LLM_TOKEN_LIMITS = {
    "glm-4.7": 131072,
    "glm-4.7-flash": 131072,
    "glm-4-flash": 128000,
    "glm-4": 128000,
    "glm_5llm": 128000,
    "glm-5llm": 128000,
    "glm-5": 128000,
}

DEFAULT_MAX_CHARS = 800
DEFAULT_SOFT_MIN_CHARS = 240
DEFAULT_OVERLAP_CHARS = 60
DEFAULT_MAX_HEADING_LEVEL = 2


@dataclass(slots=True)
class ChunkConfig:
    max_chars: int = DEFAULT_MAX_CHARS
    max_tokens: int | None = None
    soft_min_chars: int = DEFAULT_SOFT_MIN_CHARS
    overlap_chars: int = DEFAULT_OVERLAP_CHARS
    max_heading_level: int = DEFAULT_MAX_HEADING_LEVEL
    embedding_token_limit: int | None = None
    llm_token_limit: int | None = None
    llm_reserved_tokens: int = 1024


@dataclass(slots=True)
class Section:
    title: str
    level: int


@dataclass(slots=True)
class Chunk:
    chunk_id: str
    doc_id: str
    section_path: list[str]
    section_level: int
    prev_id: str | None = None
    next_id: str | None = None
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_export_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "chunk_id": self.chunk_id,
            "text": self.text,
        }
        if self.prev_id is not None:
            payload["prev_id"] = self.prev_id
        if self.next_id is not None:
            payload["next_id"] = self.next_id
        return payload


@dataclass(slots=True)
class Segment:
    text: str
    kind: str
    start_line: int
    end_line: int


class FlightManualChunkSplitter:
    def __init__(self, config: ChunkConfig | None = None) -> None:
        self.config = config or ChunkConfig()
        self._resolve_model_limits()

    def split(self, text: str, doc_id: str) -> list[Chunk]:
        sections = self._parse_sections_by_headings(text)
        stage_one_chunks = self._build_stage_one_chunks(sections, doc_id)
        final_chunks = self._build_stage_two_chunks(stage_one_chunks, doc_id)
        self._assign_chunk_ids(final_chunks, doc_id)
        self._link_chunks(final_chunks)
        return final_chunks

    def dump_dicts(self, chunks: list[Chunk]) -> list[dict[str, object]]:
        return [chunk.to_export_dict() for chunk in chunks]

    def _resolve_model_limits(self) -> None:
        if self.config.embedding_token_limit is None:
            value = str(os.environ.get("POH_EMBEDDING_MAX_TOKENS", "")).strip()
            if value:
                try:
                    self.config.embedding_token_limit = max(128, int(value))
                except ValueError:
                    self.config.embedding_token_limit = None
            else:
                embedding_model = str(os.environ.get("POH_EMBEDDING_MODEL", "")).strip().lower()
                self.config.embedding_token_limit = EMBEDDING_TOKEN_LIMITS.get(embedding_model)

        if self.config.llm_token_limit is None:
            value = str(os.environ.get("POH_LLM_MAX_TOKENS", "")).strip()
            if value:
                try:
                    self.config.llm_token_limit = max(512, int(value))
                except ValueError:
                    self.config.llm_token_limit = None
            else:
                chat_model = str(os.environ.get("POH_CHAT_MODEL", "")).strip().lower()
                self.config.llm_token_limit = LLM_TOKEN_LIMITS.get(chat_model)

    def _final_token_limit(self) -> int:
        limits: list[int] = []
        if self.config.max_tokens is not None:
            limits.append(max(8, int(self.config.max_tokens)))
        if self.config.embedding_token_limit is not None:
            limits.append(max(8, int(self.config.embedding_token_limit)))
        if self.config.llm_token_limit is not None:
            reserved = max(0, int(self.config.llm_reserved_tokens))
            limits.append(max(8, int(self.config.llm_token_limit) - reserved))
        if not limits:
            return max(8, int(self.config.max_chars / 4))
        return min(limits)

    def _effective_char_limit(self, token_limit: int | None = None) -> int:
        if token_limit is None:
            token_limit = self._final_token_limit()
        if self.config.max_tokens is None:
            return max(32, self.config.max_chars)
        return max(32, min(self.config.max_chars, token_limit * 4))

    def _split_heading_level(self, text: str) -> int:
        requested = max(1, min(6, int(self.config.max_heading_level or 2)))
        available_levels = sorted(
            {
                len(match.group(1))
                for line in str(text or "").splitlines()
                for match in [HEADING_PATTERN.match(line.strip())]
                if match
            }
        )
        if not available_levels:
            return requested
        eligible_levels = [level for level in available_levels if level <= requested]
        if eligible_levels:
            return max(eligible_levels)
        return min(available_levels)

    def _parse_sections_by_headings(self, text: str) -> list[dict[str, Any]]:
        split_level = self._split_heading_level(text)
        lines = text.splitlines()
        stack: list[Section] = []
        sections: list[dict[str, Any]] = []
        body_buffer: list[str] = []
        body_line_start: int | None = None

        def flush_body(line_end: int) -> None:
            nonlocal body_line_start
            if not body_buffer:
                return
            body = "\n".join(body_buffer).strip()
            body_buffer.clear()
            if not body:
                body_line_start = None
                return
            section_path = [item.title for item in stack]
            section_level = stack[-1].level if stack else 0
            sections.append(
                {
                    "section_path": section_path,
                    "section_level": section_level,
                    "body": body,
                    "line_start": body_line_start or 1,
                    "line_end": line_end,
                }
            )
            body_line_start = None

        for line_number, line in enumerate(lines, start=1):
            heading_match = HEADING_PATTERN.match(line)
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level <= split_level:
                    flush_body(line_number - 1)
                    while stack and stack[-1].level >= level:
                        stack.pop()
                    stack.append(Section(title=title, level=level))
                    continue

            if body_line_start is None and line.strip():
                body_line_start = line_number
            body_buffer.append(line)

        flush_body(len(lines))
        return sections

    def _build_stage_one_chunks(self, sections: list[dict[str, Any]], doc_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        for index, section in enumerate(sections, start=1):
            body = str(section.get("body", "")).strip()
            if not body:
                continue
            section_path = [part.strip() for part in section.get("section_path", []) if str(part).strip()]
            heading_context = self._build_heading_context(section_path)
            full_text = self._join_context_and_body(heading_context, body)
            chunks.append(
                Chunk(
                    chunk_id=f"stage1_{index:05d}",
                    doc_id=doc_id,
                    section_path=section_path,
                    section_level=int(section.get("section_level") or 0),
                    text=full_text,
                    metadata={
                        "stage": "heading_split",
                        "heading_context": heading_context,
                        "leaf_body": body,
                        "char_count": len(full_text),
                        "token_estimate": self._estimate_tokens(full_text),
                        "line_start": section.get("line_start"),
                        "line_end": section.get("line_end"),
                    },
                )
            )
        return chunks

    def _build_stage_two_chunks(self, stage_one_chunks: list[Chunk], doc_id: str) -> list[Chunk]:
        token_limit = self._final_token_limit()
        char_limit = self._effective_char_limit(token_limit)
        final_chunks: list[Chunk] = []

        for source_chunk in stage_one_chunks:
            heading_context = str(source_chunk.metadata.get("heading_context", "")).strip()
            leaf_body = str(source_chunk.metadata.get("leaf_body", "")).strip()
            if not leaf_body and source_chunk.text.strip():
                leaf_body = source_chunk.text.strip()

            heading_token_cost = self._estimate_tokens(heading_context)
            heading_char_cost = len(heading_context)
            body_token_limit = max(8, token_limit - heading_token_cost - 2)
            body_char_limit = max(32, char_limit - heading_char_cost - 1)

            if self._fits_limits(leaf_body, body_char_limit, body_token_limit):
                body_segments = [leaf_body]
            else:
                segmented = self._semantic_split_body(
                    body=leaf_body,
                    max_chars=body_char_limit,
                    max_tokens=body_token_limit,
                )
                body_segments = [item.text for item in segmented if item.text.strip()]

            if not body_segments:
                body_segments = [leaf_body]

            for piece_index, body_text in enumerate(body_segments, start=1):
                full_text = self._join_context_and_body(heading_context, body_text)
                final_chunks.append(
                    Chunk(
                        chunk_id="",
                        doc_id=doc_id,
                        section_path=list(source_chunk.section_path),
                        section_level=source_chunk.section_level,
                        text=full_text,
                        metadata={
                            "stage": "semantic_split",
                            "char_count": len(full_text),
                            "token_estimate": self._estimate_tokens(full_text),
                            "piece_index": piece_index,
                            "source_stage1_chunk": source_chunk.chunk_id,
                            "split_strategy": "heading_then_token_semantic",
                        },
                    )
                )

        return final_chunks

    def _build_heading_context(self, section_path: list[str]) -> str:
        if not section_path:
            return ""
        lines: list[str] = []
        for level, title in enumerate(section_path, start=1):
            heading_level = min(level, 6)
            lines.append(f"{'#' * heading_level} {title}")
        return "\n".join(lines).strip()

    def _join_context_and_body(self, heading_context: str, body: str) -> str:
        context = heading_context.strip()
        content = body.strip()
        if context and content:
            return f"{context}\n\n{content}"
        if context:
            return context
        return content

    def _semantic_split_body(
        self,
        body: str,
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        return self._semantic_split_body_with_preferred_level3(
            body=body,
            max_chars=max_chars,
            max_tokens=max_tokens,
            line_offset=1,
        )

    def _semantic_split_body_with_preferred_level3(
        self,
        body: str,
        max_chars: int,
        max_tokens: int,
        line_offset: int,
    ) -> list[Segment]:
        seed = Segment(
            text=body.strip(),
            kind="paragraph",
            start_line=line_offset,
            end_line=max(line_offset, line_offset + len(body.splitlines()) - 1),
        )
        if self._fits_limits(seed.text, max_chars, max_tokens):
            return [seed]

        preferred = self._split_by_level3_headings(body, line_offset=line_offset)
        if len(preferred) > 1:
            output: list[Segment] = []
            for segment in preferred:
                if self._fits_limits(segment.text, max_chars, max_tokens):
                    output.append(segment)
                    continue
                output.extend(
                    self._semantic_split_body_generic(
                        body=segment.text,
                        max_chars=max_chars,
                        max_tokens=max_tokens,
                        line_offset=segment.start_line,
                    )
                )
            return self._merge_level3_segments(output, max_chars, max_tokens)

        return self._semantic_split_body_generic(
            body=body,
            max_chars=max_chars,
            max_tokens=max_tokens,
            line_offset=line_offset,
        )

    def _semantic_split_body_generic(
        self,
        body: str,
        max_chars: int,
        max_tokens: int,
        line_offset: int,
    ) -> list[Segment]:
        segments = self._segment_body(body=body, line_offset=line_offset)
        expanded = self._split_oversized_segments(segments, max_chars, max_tokens)
        merged = self._merge_segments(expanded, max_chars, max_tokens)

        output: list[Segment] = []
        for segment in merged:
            if self._fits_limits(segment.text, max_chars, max_tokens):
                output.append(segment)
            else:
                output.extend(self._fallback_split_segment(segment, max_chars, max_tokens))
        return output

    def _split_by_level3_headings(self, body: str, line_offset: int) -> list[Segment]:
        lines = body.splitlines()
        segments: list[Segment] = []
        current_lines: list[str] = []
        current_start = line_offset
        current_kind = "preface"
        found_level3 = False

        def flush(end_line: int) -> None:
            nonlocal current_lines, current_start, current_kind
            text = "\n".join(current_lines).strip()
            if text:
                segments.append(
                    Segment(
                        text=text,
                        kind=current_kind,
                        start_line=current_start,
                        end_line=end_line,
                    )
                )
            current_lines = []
            current_kind = "preface"

        for index, line in enumerate(lines):
            absolute_line = line_offset + index
            stripped = line.strip()
            heading_match = HEADING_PATTERN.match(stripped)
            is_level3 = bool(heading_match and len(heading_match.group(1)) == 3)
            if is_level3:
                found_level3 = True
                if current_lines:
                    flush(absolute_line - 1)
                current_lines = [stripped]
                current_start = absolute_line
                current_kind = "level3_block"
                continue

            if not current_lines:
                current_start = absolute_line
            current_lines.append(stripped if stripped else "")

        if current_lines:
            flush(line_offset + len(lines) - 1)

        if not found_level3:
            return []
        return [segment for segment in segments if segment.text.strip()]

    def _merge_level3_segments(
        self,
        segments: list[Segment],
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        if not segments:
            return []

        merged: list[Segment] = []
        current = segments[0]

        for segment in segments[1:]:
            candidate_text = f"{current.text}\n{segment.text}"
            can_merge = current.kind == "preface"
            if can_merge and self._fits_limits(candidate_text, max_chars, max_tokens):
                current = Segment(
                    text=candidate_text,
                    kind=segment.kind,
                    start_line=current.start_line,
                    end_line=segment.end_line,
                )
                continue
            merged.append(current)
            current = segment

        merged.append(current)
        return merged

    def _segment_body(self, body: str, line_offset: int) -> list[Segment]:
        lines = body.splitlines()
        segments: list[Segment] = []
        current_lines: list[str] = []
        current_kind: str | None = None
        current_start_line = line_offset

        def flush(end_line: int) -> None:
            nonlocal current_lines, current_kind, current_start_line
            text = "\n".join(current_lines).strip()
            if text:
                segments.append(
                    Segment(
                        text=text,
                        kind=current_kind or "paragraph",
                        start_line=current_start_line,
                        end_line=end_line,
                    )
                )
            current_lines = []
            current_kind = None

        for index, line in enumerate(lines):
            absolute_line = line_offset + index
            stripped = line.strip()
            if not stripped:
                if current_lines and current_kind in {"paragraph", "table"}:
                    current_lines.append("")
                continue

            line_kind = self._classify_line(stripped)
            if current_kind is None:
                current_kind = line_kind
                current_start_line = absolute_line
                current_lines = [stripped]
                continue

            if self._should_start_new_segment(current_kind, line_kind, stripped):
                flush(absolute_line - 1)
                current_kind = line_kind
                current_start_line = absolute_line
                current_lines = [stripped]
                continue

            current_lines.append(stripped)

        if current_lines:
            flush(line_offset + len(lines) - 1)

        return segments

    def _classify_line(self, line: str) -> str:
        heading_match = HEADING_PATTERN.match(line)
        if heading_match and len(heading_match.group(1)) >= 3:
            return "subheading"
        if WARNING_PATTERN.match(line):
            return "warning"
        if ORDERED_STEP_PATTERN.match(line):
            return "step"
        if UNORDERED_STEP_PATTERN.match(line):
            return "bullet"
        if TABLE_ROW_PATTERN.match(line) or TABLE_SEPARATOR_PATTERN.match(line):
            return "table"
        return "paragraph"

    def _should_start_new_segment(self, current_kind: str, next_kind: str, next_line: str) -> bool:
        if next_kind == "subheading":
            return True
        if current_kind == "subheading":
            return False
        if next_kind in {"warning", "step", "bullet"} and current_kind != next_kind:
            return True
        if current_kind == "table" and next_kind != "table":
            return True
        if current_kind != "table" and next_kind == "table":
            return True
        if current_kind == "paragraph" and ORDERED_STEP_PATTERN.match(next_line):
            return True
        return False

    def _split_oversized_segments(
        self,
        segments: list[Segment],
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        expanded: list[Segment] = []
        for segment in segments:
            if self._fits_limits(segment.text, max_chars, max_tokens):
                expanded.append(segment)
                continue

            if segment.kind in {"paragraph", "warning", "subheading"}:
                expanded.extend(self._split_long_sentences(segment, max_chars, max_tokens))
                continue

            if segment.kind in {"step", "bullet"}:
                expanded.extend(self._split_long_multiline_segment(segment, max_chars, max_tokens))
                continue

            expanded.extend(self._fallback_split_segment(segment, max_chars, max_tokens))
        return expanded

    def _split_long_sentences(
        self,
        segment: Segment,
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        sentences = [part.strip() for part in SENTENCE_SPLIT_PATTERN.split(segment.text) if part.strip()]
        if len(sentences) <= 1:
            return self._fallback_split_segment(segment, max_chars, max_tokens)

        output: list[Segment] = []
        current = ""
        for sentence in sentences:
            candidate = sentence if not current else f"{current} {sentence}"
            if self._fits_limits(candidate, max_chars, max_tokens):
                current = candidate
                continue
            if current:
                output.append(self._clone_segment(segment, current))
            current = sentence
        if current:
            output.append(self._clone_segment(segment, current))
        return output

    def _split_long_multiline_segment(
        self,
        segment: Segment,
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        parts = [line.strip() for line in segment.text.splitlines() if line.strip()]
        output: list[Segment] = []
        current: list[str] = []

        for part in parts:
            candidate_text = "\n".join(current + [part]).strip()
            if candidate_text and self._fits_limits(candidate_text, max_chars, max_tokens):
                current.append(part)
                continue
            if current:
                output.append(self._clone_segment(segment, "\n".join(current)))
            current = self._build_overlap_lines(current, part)

        if current:
            output.append(self._clone_segment(segment, "\n".join(current)))
        return output

    def _fallback_split_segment(
        self,
        segment: Segment,
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        text = segment.text
        output: list[Segment] = []
        start = 0
        hard_char_limit = max(8, min(max_chars, max_tokens * 4))

        while start < len(text):
            end = min(start + hard_char_limit, len(text))
            piece = text[start:end].strip()
            while piece and not self._fits_limits(piece, max_chars, max_tokens) and end > start + 1:
                end = max(start + 1, end - max(1, (end - start) // 4))
                piece = text[start:end].strip()
            if piece:
                output.append(self._clone_segment(segment, piece))
            if end >= len(text):
                break
            next_start = max(0, end - self.config.overlap_chars)
            if next_start <= start:
                next_start = end
            start = next_start

        return output

    def _merge_segments(
        self,
        segments: list[Segment],
        max_chars: int,
        max_tokens: int,
    ) -> list[Segment]:
        if not segments:
            return []

        merged: list[Segment] = []
        current = segments[0]

        for segment in segments[1:]:
            candidate_text = f"{current.text}\n{segment.text}"
            candidate_kind = current.kind if current.kind == segment.kind else "mixed"

            if self._fits_limits(candidate_text, max_chars, max_tokens):
                current = Segment(
                    text=candidate_text,
                    kind=candidate_kind,
                    start_line=current.start_line,
                    end_line=segment.end_line,
                )
                continue

            if (
                len(current.text) < self.config.soft_min_chars
                and self._estimate_tokens(candidate_text) <= max_tokens
                and len(candidate_text) <= max_chars + self.config.overlap_chars
            ):
                current = Segment(
                    text=candidate_text,
                    kind=candidate_kind,
                    start_line=current.start_line,
                    end_line=segment.end_line,
                )
                continue

            merged.append(current)
            current = Segment(
                text=self._apply_overlap(current.text, segment.text),
                kind=segment.kind,
                start_line=segment.start_line,
                end_line=segment.end_line,
            )

        merged.append(current)
        return merged

    def _apply_overlap(self, previous: str, current: str) -> str:
        if self.config.overlap_chars <= 0:
            return current
        tail_lines: list[str] = []
        total = 0
        for line in reversed(previous.splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            projected = total + len(stripped)
            if tail_lines and projected > self.config.overlap_chars:
                break
            tail_lines.insert(0, stripped)
            total = projected
            if total >= self.config.overlap_chars:
                break
        overlap = "\n".join(tail_lines).strip()
        if not overlap or current.startswith(overlap):
            return current
        return f"{overlap}\n{current}"

    def _build_overlap_lines(self, previous_lines: list[str], next_line: str) -> list[str]:
        if self.config.overlap_chars <= 0 or not previous_lines:
            return [next_line]
        carry: list[str] = []
        total = 0
        for line in reversed(previous_lines):
            projected = total + len(line)
            if carry and projected > self.config.overlap_chars:
                break
            carry.insert(0, line)
            total = projected
            if total >= self.config.overlap_chars:
                break
        return carry + [next_line]

    def _clone_segment(self, segment: Segment, text: str) -> Segment:
        return Segment(
            text=text.strip(),
            kind=segment.kind,
            start_line=segment.start_line,
            end_line=segment.end_line,
        )

    def _estimate_tokens(self, text: str) -> int:
        return max(1, int(len(text) / 4))

    def _fits_limits(self, text: str, max_chars: int, max_tokens: int) -> bool:
        return len(text) <= max_chars and self._estimate_tokens(text) <= max_tokens

    def _assign_chunk_ids(self, chunks: list[Chunk], doc_id: str) -> None:
        safe_doc_id = self._safe_doc_id(doc_id)
        for index, chunk in enumerate(chunks, start=1):
            chunk.chunk_id = f"chunk_{safe_doc_id}_{index:05d}"

    def _safe_doc_id(self, value: str) -> str:
        text = str(value).strip()
        if not text:
            return "document"
        return re.sub(r"\s+", "_", text)

    def _link_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            chunk.prev_id = None
            chunk.next_id = None

        grouped: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in chunks:
            group_id = str(chunk.metadata.get("source_stage1_chunk", "")).strip()
            if not group_id:
                continue
            grouped[group_id].append(chunk)

        for _, group_chunks in grouped.items():
            if len(group_chunks) <= 1:
                continue
            for index, chunk in enumerate(group_chunks):
                chunk.prev_id = group_chunks[index - 1].chunk_id if index > 0 else None
                chunk.next_id = (
                    group_chunks[index + 1].chunk_id
                    if index + 1 < len(group_chunks)
                    else None
                )


# Backward compatibility for existing imports.
FlightManualChunkSplitterV2 = FlightManualChunkSplitter

UNIFIED_EXTRACTION_PROMPT_PATH = Path(
    os.environ.get(
        "POH_UNIFIED_PROMPT_PATH",
        str(Path(__file__).resolve().parent / "prompt_v1.md"),
    )
)

UNIFIED_USER_MESSAGE_TEMPLATE = """Chunk ID: {chunk_id}
文本：
\"\"\"
{content}
\"\"\"
"""

EXTRACTION_PIPELINE_VERSION = "single_stage_chunk_v1"

LLM_REQUEST_TIMEOUT_SECONDS = max(
    5.0,
    float(os.environ.get("POH_LLM_REQUEST_TIMEOUT_SECONDS", "90")),
)
LOCAL_EXTRACTION_TIMEOUT_SECONDS = max(
    30.0,
    float(os.environ.get("POH_LOCAL_EXTRACTION_TIMEOUT_SECONDS", "300")),
)
LLM_RESPONSE_MAX_TOKENS = max(
    512,
    int(os.environ.get("POH_LLM_RESPONSE_MAX_TOKENS", "16384")),
)
OLLAMA_THINK_LEVEL = str(os.environ.get("POH_OLLAMA_THINK_LEVEL", "low")).strip().lower()


def _normalize_section_path(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        return []
    return [part.strip() for part in text.split(" > ") if part.strip()]


def _coerce_string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    if not text:
        return []
    return [text]


def _unique_strings(values: list[str]) -> list[str]:
    seen: set[str] = set()
    items: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        items.append(text)
    return items


class DirectLLMJsonExtractor:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = "glm-5",
        chat_provider: str = "zhipu",
        ollama_base_url: str = "http://localhost:11434",
        max_concurrency: int = 3,
        cache_dir: str | None = None,
    ) -> None:
        self.backend = UnifiedLLMBackend(
            api_key=api_key,
            chat_provider=chat_provider,
            chat_model=model,
            embedding_provider=None,
            embedding_model=None,
            ollama_base_url=ollama_base_url,
        )
        self.model = self.backend.chat_model
        self.semaphore = asyncio.Semaphore(max(1, int(max_concurrency)))
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        self.prompt_path = UNIFIED_EXTRACTION_PROMPT_PATH.expanduser().resolve()
        self.system_prompt = self._load_system_prompt()
        self.request_timeout_seconds = (
            LOCAL_EXTRACTION_TIMEOUT_SECONDS
            if self.backend.chat_provider in LOCAL_LLM_PROVIDERS
            else LLM_REQUEST_TIMEOUT_SECONDS
        )
        self.response_max_tokens = LLM_RESPONSE_MAX_TOKENS
        self.extract_cache_dir = self.cache_dir / "extract" if self.cache_dir else None
        if self.extract_cache_dir:
            self.extract_cache_dir.mkdir(parents=True, exist_ok=True)

    def _load_system_prompt(self) -> str:
        try:
            content = self.prompt_path.read_text(encoding="utf-8").strip()
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Unified extraction prompt not found: {self.prompt_path}") from exc
        if not content:
            raise ValueError(f"Unified extraction prompt is empty: {self.prompt_path}")
        return content

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=path.name,
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            temp_path = Path(handle.name)
        temp_path.replace(path)

    @staticmethod
    def _read_json_file(path: Path) -> dict[str, Any] | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _cache_key(self, payload: dict[str, Any]) -> str:
        return hashlib.sha1(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def _cache_path(self, cache_key: str) -> Path | None:
        if not self.extract_cache_dir:
            return None
        return self.extract_cache_dir / f"{cache_key}.json"

    def _build_cache_key(self, *, chunk_id: str, user_message: str) -> str:
        return self._cache_key(
            {
                "pipeline_version": EXTRACTION_PIPELINE_VERSION,
                "model": self.model,
                "prompt_path": str(self.prompt_path),
                "system_prompt": self.system_prompt,
                "chunk_id": chunk_id,
                "user_message": user_message,
            }
        )

    def _load_cache(self, cache_key: str) -> dict[str, Any] | None:
        cache_path = self._cache_path(cache_key)
        if not cache_path or not cache_path.exists():
            return None
        payload = self._read_json_file(cache_path)
        if not payload:
            return None
        cached = payload.get("payload")
        return cached if isinstance(cached, dict) else None

    def _save_cache(self, *, cache_key: str, chunk_id: str, payload: dict[str, Any]) -> None:
        cache_path = self._cache_path(cache_key)
        if not cache_path:
            return
        self._write_json_atomic(
            cache_path,
            {
                "cache_key": cache_key,
                "model": self.model,
                "prompt_path": str(self.prompt_path),
                "chunk_id": chunk_id,
                "payload": payload,
            },
        )

    @staticmethod
    def _extract_heading_path_from_content(content: str) -> list[str]:
        headings: list[str] = []
        for raw_line in str(content or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if not line.startswith("#"):
                if headings:
                    break
                continue
            title = line.lstrip("#").strip()
            if title:
                headings.append(title)
        return headings

    def _resolve_section_path(self, chunk: dict[str, Any]) -> list[str]:
        section_path = _normalize_section_path(chunk.get("section_path", []))
        if section_path:
            return section_path
        return self._extract_heading_path_from_content(str(chunk.get("text", "")))

    def _build_user_message(self, *, chunk_id: str, content: str) -> str:
        return UNIFIED_USER_MESSAGE_TEMPLATE.format(
            chunk_id=chunk_id,
            content=content,
        )

    def _request_json(self, *, system_prompt: str, user_message: str) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        # Structured extraction should spend tokens on the final JSON, not reasoning text.
        content = self.backend.chat(
            messages,
            temperature=0.1,
            response_format_json=False,
            max_tokens=self.response_max_tokens,
            timeout=self.request_timeout_seconds,
            thinking={"type": "disabled"},
        )
        return UnifiedLLMBackend.parse_json_payload(content)

    def _request_payload(self, user_message: str) -> dict[str, Any]:
        return self._request_json(
            system_prompt=self.system_prompt,
            user_message=user_message,
        )

    @staticmethod
    def _filter_connected_entities(
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if not entities:
            return [], []

        entity_by_name = {
            entity_name(item): item
            for item in entities
            if entity_name(item)
        }
        if not entity_by_name:
            return [], []

        valid_names = set(entity_by_name)
        filtered_relations = [
            relation
            for relation in relations
            if relationship_source(relation) in valid_names and relationship_target(relation) in valid_names
        ]

        step_names = {
            name
            for name, item in entity_by_name.items()
            if entity_type(item) == "步骤实体"
        }
        condition_names = {
            name
            for name, item in entity_by_name.items()
            if entity_type(item) == "条件实体"
        }
        program_names = {
            name
            for name, item in entity_by_name.items()
            if entity_type(item) == "程序名称实体"
        }

        incoming_next_targets = {
            relationship_target(relation)
            for relation in filtered_relations
            if str(relation.get("keyword") or "").strip().lower() == "next_step"
            and relationship_source(relation) in step_names
            and relationship_target(relation) in step_names
        }

        filtered_relations = [
            relation
            for relation in filtered_relations
            if not (
                str(relation.get("keyword") or "").strip().lower() == "apply_when"
                and relationship_source(relation) in step_names
                and relationship_target(relation) in condition_names
                and relationship_source(relation) not in incoming_next_targets
            )
        ]

        connected_conditions = {
            relationship_target(relation)
            for relation in filtered_relations
            if str(relation.get("keyword") or "").strip().lower() == "apply_when"
            and relationship_source(relation) in step_names
            and relationship_target(relation) in condition_names
        }

        kept_entities = [
            item
            for item in entities
            if entity_type(item) != "条件实体" or entity_name(item) in connected_conditions
        ]
        kept_names = {
            entity_name(item)
            for item in kept_entities
            if entity_name(item)
        }
        filtered_relations = [
            relation
            for relation in filtered_relations
            if relationship_source(relation) in kept_names and relationship_target(relation) in kept_names
        ]

        if not program_names:
            return kept_entities, filtered_relations

        adjacency: dict[str, set[str]] = defaultdict(set)
        for relation in filtered_relations:
            source = relationship_source(relation)
            target = relationship_target(relation)
            adjacency[source].add(target)
            adjacency[target].add(source)

        reachable: set[str] = set()
        queue = list(program_names & kept_names)
        while queue:
            current = queue.pop()
            if current in reachable:
                continue
            reachable.add(current)
            queue.extend(node for node in adjacency.get(current, set()) if node not in reachable)

        if not reachable:
            return kept_entities, filtered_relations

        kept_entities = [
            item
            for item in kept_entities
            if entity_name(item) in reachable
        ]
        kept_names = {
            entity_name(item)
            for item in kept_entities
            if entity_name(item)
        }
        filtered_relations = [
            relation
            for relation in filtered_relations
            if relationship_source(relation) in kept_names and relationship_target(relation) in kept_names
        ]
        return kept_entities, filtered_relations

    async def _extract_unit(
        self,
        *,
        chunk_id: str,
        content: str,
    ) -> tuple[dict[str, Any], str]:
        user_message = self._build_user_message(chunk_id=chunk_id, content=content)
        try:
            async with self.semaphore:
                payload = await asyncio.to_thread(self._request_payload, user_message)
        except Exception as exc:
            return {}, str(exc).strip() or repr(exc)

        entities = self._materialize_entities(payload, chunk_id)
        relations = self._materialize_relationships(payload, chunk_id)
        entities, relations = self._filter_connected_entities(entities, relations)
        return {
            "entities": entities,
            "relations": relations,
        }, ""

    @staticmethod
    def _materialize_entities(payload: dict[str, Any], chunk_id: str) -> list[dict[str, Any]]:
        items = payload.get("entities", [])
        if not isinstance(items, list):
            return []
        entities: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            entity = dict(item)
            if not str(entity.get("original_chunk_id", "")).strip():
                entity["original_chunk_id"] = chunk_id
            entities.append(entity)
        return entities

    @staticmethod
    def _materialize_relationships(payload: dict[str, Any], chunk_id: str) -> list[dict[str, Any]]:
        items = payload.get("relationships")
        if not isinstance(items, list):
            items = payload.get("relations", [])
        if not isinstance(items, list):
            return []
        relationships: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            relation = dict(item)
            if not str(relation.get("original_chunk_id", "")).strip():
                relation["original_chunk_id"] = chunk_id
            relationships.append(relation)
        return relationships

    async def extract_chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        if not chunk_id:
            return {
                "chunk_id": "",
                "section_path": self._resolve_section_path(chunk),
                "payload": {},
                "error": "missing chunk_id",
            }

        section_path = self._resolve_section_path(chunk)
        user_message = self._build_user_message(
            chunk_id=chunk_id,
            content=str(chunk.get("text", "")),
        )
        cache_key = self._build_cache_key(chunk_id=chunk_id, user_message=user_message)
        payload = self._load_cache(cache_key)
        error = ""

        if payload is None:
            payload, error = await self._extract_unit(
                chunk_id=chunk_id,
                content=str(chunk.get("text", "")),
            )
            if not isinstance(payload, dict):
                payload = {"entities": [], "relations": []}
            if not error:
                self._save_cache(cache_key=cache_key, chunk_id=chunk_id, payload=payload)

        raw_payload = dict(payload) if isinstance(payload, dict) else {}

        result: dict[str, Any] = {
            "chunk_id": chunk_id,
            "section_path": section_path,
            "payload": raw_payload,
            "error": error,
        }
        return result

    async def extract_chunks(self, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        results = await asyncio.gather(*(self.extract_chunk(chunk) for chunk in chunks))
        errors: list[str] = []

        for result in results:
            chunk_id = str(result.get("chunk_id", "")).strip()
            error = str(result.get("error", "")).strip()
            if error:
                errors.append(f"{chunk_id}: {error}" if chunk_id else error)

        return {
            "chunk_count": len(chunks),
            "results": results,
            "errors": errors,
        }

@dataclass(slots=True)
class KnowledgeGenerationResult:
    chunks_path: str
    extracted_path: str
    chunk_count: int
    entity_count: int
    relationship_count: int
    errors: list[str]


class KnowledgeGenerator:
    def __init__(
        self,
        *,
        api_key: str | None,
        chat_model: str,
        chat_provider: str = "zhipu",
        ollama_base_url: str = "http://localhost:11434",
        max_concurrency: int = 3,
    ) -> None:
        self.api_key = api_key
        self.chat_model = chat_model
        self.chat_provider = chat_provider
        self.ollama_base_url = ollama_base_url
        self.max_concurrency = max(1, int(max_concurrency))

    def build(
        self,
        markdown_path: str,
        output_dir: str,
        *,
        doc_id: str | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        soft_min_chars: int = DEFAULT_SOFT_MIN_CHARS,
        overlap_chars: int = DEFAULT_OVERLAP_CHARS,
        max_heading_level: int = DEFAULT_MAX_HEADING_LEVEL,
    ) -> KnowledgeGenerationResult:
        source_path = Path(markdown_path).expanduser().resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"Markdown file not found: {source_path}")

        output_root = Path(output_dir).expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        resolved_doc_id = doc_id or source_path.stem
        cache_root = output_root / "extract_cache"
        chunks_path = output_root / "chunks.json"
        extracted_path = output_root / "extracted_kg.json"

        markdown_text = source_path.read_text(encoding="utf-8")
        splitter = FlightManualChunkSplitter(
            ChunkConfig(
                max_chars=max_chars,
                soft_min_chars=soft_min_chars,
                overlap_chars=overlap_chars,
                max_heading_level=max_heading_level,
            )
        )
        chunks = splitter.split(markdown_text, doc_id=resolved_doc_id)
        chunk_dicts = splitter.dump_dicts(chunks)
        chunks_path.write_text(json.dumps(chunk_dicts, ensure_ascii=False, indent=2), encoding="utf-8")

        extractor = DirectLLMJsonExtractor(
            api_key=self.api_key,
            model=self.chat_model,
            chat_provider=self.chat_provider,
            ollama_base_url=self.ollama_base_url,
            max_concurrency=self.max_concurrency,
            cache_dir=str(cache_root),
        )
        extracted = asyncio.run(extractor.extract_chunks(chunk_dicts))
        extracted_payload_list = [
            result.get("payload", {})
            for result in extracted.get("results", [])
            if isinstance(result, dict) and isinstance(result.get("payload"), dict)
        ]
        extracted_path.write_text(
            json.dumps(extracted_payload_list, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return KnowledgeGenerationResult(
            chunks_path=str(chunks_path),
            extracted_path=str(extracted_path),
            chunk_count=len(chunk_dicts),
            entity_count=len(extracted_entities(extracted)),
            relationship_count=len(extracted_relationships(extracted)),
            errors=[str(item).strip() for item in extracted.get("errors", []) if str(item).strip()],
        )
