"""Bounded OpenAI-compatible transport for the reranking prompt."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from urllib.parse import urlsplit


class ProviderUnavailable(RuntimeError):
    pass


class APIRequestError(RuntimeError):
    def __init__(self, error):
        self.status = getattr(error, "status_code", None)
        super().__init__(type(error).__name__)

    @property
    def retryable(self):
        return self.status is None or self.status in {408, 409, 429} or self.status >= 500


class OpenAICompatibleScorer:
    """Initialize the optional API dependency only when reranking is requested."""

    def __init__(self, provider=None):
        self._provider = provider
        self.model = provider["model"] if provider else os.getenv("OPENAI_MODEL") or "gpt-4o"
        self._client = None
        self._use_json_mode = True
        self._max_tokens = 4096
        self.response_metadata = {}

    @classmethod
    def from_yaml(cls, path, provider_name=None):
        import yaml

        try:
            config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            name = provider_name or config["active_provider"]
            provider = config["providers"][name]
        except (OSError, TypeError, KeyError, yaml.YAMLError):
            raise ValueError("Unable to read the selected LLM provider from the YAML config") from None
        required = ("model", "base_url", "api_key")
        if not isinstance(provider, dict) or any(not isinstance(provider.get(k), str)
                                               or not provider[k] for k in required):
            raise ValueError("The selected LLM provider requires model, base_url and api_key strings")
        fields = (*required, "first_content_timeout_s", "max_tokens", "chat_template_kwargs")
        return cls({field: provider[field] for field in fields if field in provider})

    def _connect(self):
        base = (self._provider["base_url"] if self._provider else
                os.getenv("OPENAI_API_BASE_URL") or os.getenv("OPENAI_BASE_URL"))
        key = self._provider["api_key"] if self._provider else os.getenv("OPENAI_API_KEY")
        local = base and urlsplit(base).hostname in {"127.0.0.1", "localhost", "::1"}
        if not key and not local:
            raise ProviderUnavailable("OPENAI_API_KEY is unset")
        try:
            from openai import DefaultHttpxClient, OpenAI
        except ImportError as error:
            raise ProviderUnavailable("OpenAI-compatible API client is unavailable") from error

        try:
            configured = self._provider or {}
            timeout = float(os.getenv("PBBO_LLM_TIMEOUT_SECONDS")
                            or configured.get("first_content_timeout_s") or 60)
            self._max_tokens = int(os.getenv("PBBO_LLM_MAX_TOKENS") or configured.get("max_tokens") or 4096)
        except ValueError as error:
            raise ProviderUnavailable("LLM timeout and output token limit must be numeric") from error
        if not math.isfinite(timeout) or timeout <= 0:
            raise ProviderUnavailable("PBBO_LLM_TIMEOUT_SECONDS must be positive")
        if self._max_tokens < 1:
            raise ProviderUnavailable("PBBO_LLM_MAX_TOKENS must be positive")
        args = {"api_key": key or "EMPTY", "timeout": timeout, "max_retries": 0}
        if base:
            args["base_url"] = base
        proxy = (os.getenv("OPENAI_PROXY") or "").strip()
        if proxy:
            args["http_client"] = DefaultHttpxClient(proxy=proxy)
        elif local or self._provider:
            args["http_client"] = DefaultHttpxClient(trust_env=False)
        self._client = OpenAI(**args)

    def __call__(self, messages):
        self.response_metadata = {}
        if self._client is None:
            self._connect()
        options = {"model": self.model, "messages": messages, "temperature": 0.0, "max_tokens": self._max_tokens}
        if self._provider and self._provider.get("chat_template_kwargs"):
            options["extra_body"] = {"chat_template_kwargs": self._provider["chat_template_kwargs"]}
        if self._use_json_mode:
            options["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**options)
        except Exception as error:
            if (
                self._use_json_mode and getattr(error, "status_code", None) in {400, 422}
                and "response_format" in str(error).lower()
            ):
                self._use_json_mode = False
                return self(messages)
            raise APIRequestError(error) from error
        if not response.choices:
            return ""
        self.response_metadata = {
            "returned_model": response.model, "finish_reason": response.choices[0].finish_reason,
        }
        if response.usage is not None:
            self.response_metadata["usage"] = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
            }
        return response.choices[0].message.content or ""


def request_scores(scorer, messages, validate, attempts, candidate_ids=()):
    failures = []
    started = time.monotonic()
    for attempt in range(1, attempts + 1):
        try:
            response = scorer(messages)
            scores = validate(response)
        except ProviderUnavailable as error:
            failures.append(str(error))
            status = "unavailable"
            break
        except APIRequestError as error:
            failures.append(f"{error} ({error.status})" if error.status else str(error))
            status = "api_error"
            if not error.retryable:
                break
            if attempt < attempts:
                time.sleep(min(2 ** (attempt - 1), 4))
        except (TypeError, ValueError) as error:
            failures.append(str(error))
            status = "invalid_response"
            allowed = (f" Score these IDs exactly once: {json.dumps(list(candidate_ids))}."
                       if candidate_ids else "")
            messages = [
                *messages[:2],
                {"role": "user", "content": f"The previous response failed validation ({error}). "
                 f"Return the complete JSON object using exactly the provided IDs.{allowed}"},
            ]
        except Exception as error:
            failures.append(type(error).__name__)
            status = "api_error"
            break
        else:
            return scores, {
                "status": "ok",
                "attempts": attempt,
                "errors": failures,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                **getattr(scorer, "response_metadata", {}),
            }
    return None, {
        "status": status,
        "attempts": attempt,
        "errors": failures,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
