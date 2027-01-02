"""Shared model utilities for ReflACT backends."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from typing import Any

_RESPONSES_API_MODELS = {
    "gpt-5.3-codex",
    "gpt-5.1-codex",
    "gpt-5.2-codex",
    "gpt-5-codex",
    "codex-mini",
    "gpt-5.4-pro",
}

_BACKEND_DEFAULT_MODELS = {
    "azure_openai": "gpt-4o",
    "openai_chat": "gpt-4o",
    "codex": "gpt-4o",
    "codex_exec": "gpt-4o",
    "claude": "claude-sonnet-4-6",
    "claude_chat": "claude-sonnet-4-6",
    "claude_code_exec": "claude-sonnet-4-6",
    "cursor_exec": "composer-2.5",
    # copilot_chat / copilot_exec deliberately use the Azure default fallback
    # from default_model_for_backend(). That fallback configures shared role
    # deployments (not the CLI model, which uses the copilot_chat model keys)
    # and keeps the openai_chat optimizer for copilot_exec non-empty.
    "qwen_chat": "Qwen/Qwen3.5-4B",
    "minimax_chat": "MiniMax-M3",
    "openai_compatible": "gpt-4o-mini",
}

_BACKEND_ALIASES = {
    "azure": "azure_openai",
    "azure_openai": "azure_openai",
    "azure-openai": "azure_openai",
    "openai_chat": "openai_chat",
    "openai": "codex",
    "codex": "codex",
    "codex_exec": "codex_exec",
    "claude": "claude_chat",
    "claude_chat": "claude_chat",
    "claude_code_exec": "claude_code_exec",
    "cursor": "cursor_exec",
    "cursor_agent": "cursor_exec",
    "cursor_exec": "cursor_exec",
    "copilot": "copilot_chat",
    "copilot_cli": "copilot_chat",
    "github_copilot": "copilot_chat",
    "copilot_chat": "copilot_chat",
    "copilot_exec": "copilot_exec",
    "anthropic": "claude_chat",
    "qwen": "qwen_chat",
    "qwen_chat": "qwen_chat",
    "minimax": "minimax_chat",
    "minimax_chat": "minimax_chat",
    "openai_compatible": "openai_compatible",
    "openai_compatible_chat": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "compat": "openai_compatible",
}


def normalize_backend_name(name: str | None) -> str:
    normalized = str(name or "").strip().lower()
    return _BACKEND_ALIASES.get(normalized, normalized or "azure_openai")


def default_model_for_backend(backend: str | None) -> str:
    return _BACKEND_DEFAULT_MODELS.get(
        normalize_backend_name(backend),
        _BACKEND_DEFAULT_MODELS["azure_openai"],
    )


def needs_responses_api(model: str) -> bool:
    normalized = str(model or "").strip().lower()
    return any(
        normalized == prefix or normalized.startswith(prefix + "-")
        for prefix in _RESPONSES_API_MODELS
    )


class TokenTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, int]] = {}

    def record(self, stage: str, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            if stage not in self._data:
                self._data[stage] = {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            entry = self._data[stage]
            entry["calls"] += 1
            entry["prompt_tokens"] += int(prompt_tokens or 0)
            entry["completion_tokens"] += int(completion_tokens or 0)

    def summary(self) -> dict[str, dict[str, int]]:
        with self._lock:
            out: dict[str, dict[str, int]] = {}
            total_prompt = total_completion = total_calls = 0
            for stage, entry in sorted(self._data.items()):
                prompt_tokens = entry["prompt_tokens"]
                completion_tokens = entry["completion_tokens"]
                out[stage] = {
                    "calls": entry["calls"],
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }
                total_prompt += prompt_tokens
                total_completion += completion_tokens
                total_calls += entry["calls"]
            out["_total"] = {
                "calls": total_calls,
                "prompt_tokens": total_prompt,
                "completion_tokens": total_completion,
                "total_tokens": total_prompt + total_completion,
            }
            return out

    def reset(self) -> None:
        with self._lock:
            self._data.clear()


tracker = TokenTracker()


@dataclass
class CompatToolFunction:
    name: str
    arguments: str

    def model_dump(self, mode: str = "json") -> dict[str, str]:
        del mode
        return {
            "name": self.name,
            "arguments": self.arguments,
        }


@dataclass
class CompatToolCall:
    id: str
    function: CompatToolFunction
    type: str = "function"

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        del mode
        return {
            "id": self.id,
            "type": self.type,
            "function": self.function.model_dump(),
        }


@dataclass
class CompatAssistantMessage:
    content: str
    tool_calls: list[CompatToolCall] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    reasoning_content: str | None = None

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        del mode
        data: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.reasoning_content is not None:
            data["reasoning_content"] = self.reasoning_content
        if self.tool_calls:
            data["tool_calls"] = [tool_call.model_dump() for tool_call in self.tool_calls]
        return data


def usage_from_openai_usage(usage: Any) -> dict[str, int]:
    if not usage:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    else:
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def usage_from_claude_usage(usage: Any) -> dict[str, int]:
    """Claude's ``input_tokens`` leave out the prompt tokens written to or read
    from the prompt cache, so add those back to get the whole prompt (the same
    meaning ``prompt_tokens`` has for OpenAI usage)."""
    if not usage:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def _count(name: str) -> int:
        value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, 0)
        try:
            return int(value or 0)
        except (OverflowError, TypeError, ValueError):
            return 0  # a bad usage field must not fail a call that worked

    prompt_tokens = _count("input_tokens") + _count("cache_creation_input_tokens") + _count("cache_read_input_tokens")
    completion_tokens = _count("output_tokens")
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def usage_from_responses_usage(usage: Any) -> dict[str, int]:
    if not usage:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("input_tokens") or 0)
        completion_tokens = int(usage.get("output_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    else:
        prompt_tokens = int(getattr(usage, "input_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def compat_message_from_chat_message(message: Any) -> CompatAssistantMessage:
    if isinstance(message, dict):
        content = message.get("content", "") or ""
        raw_tools = message.get("tool_calls", None) or []
    else:
        content = getattr(message, "content", "") or ""
        raw_tools = getattr(message, "tool_calls", None) or []
    tool_calls = []
    for tool_call in raw_tools:
        if isinstance(tool_call, dict):
            fn = tool_call.get("function") or {}
            fn_name = (fn.get("name") or "") if isinstance(fn, dict) else (getattr(fn, "name", "") or "")
            fn_args = (fn.get("arguments") or "{}") if isinstance(fn, dict) else (getattr(fn, "arguments", "{}") or "{}")
            tool_calls.append(
                CompatToolCall(
                    id=tool_call.get("id", "") or "",
                    function=CompatToolFunction(
                        name=fn_name,
                        arguments=fn_args,
                    ),
                )
            )
        else:
            function = getattr(tool_call, "function", None)
            tool_calls.append(
                CompatToolCall(
                    id=getattr(tool_call, "id", "") or "",
                    function=CompatToolFunction(
                        name=getattr(function, "name", "") or "",
                        arguments=getattr(function, "arguments", "") or "{}",
                    ),
                )
            )
    return CompatAssistantMessage(content=content, tool_calls=tool_calls)


def compat_message_from_responses_output(output: list[Any] | tuple[Any, ...]) -> CompatAssistantMessage:
    if not output or not isinstance(output, (list, tuple)):
        return CompatAssistantMessage(content="", tool_calls=[])
    text_parts: list[str] = []
    tool_calls: list[CompatToolCall] = []
    for item in output:
        item_type = item.get("type", "") if isinstance(item, dict) else (getattr(item, "type", "") or "")
        if item_type == "function_call":
            raw_arguments = item.get("arguments") if isinstance(item, dict) else getattr(item, "arguments", None)
            if raw_arguments is None:
                item_input = item.get("input", {}) if isinstance(item, dict) else getattr(item, "input", {})
                raw_arguments = json.dumps(item_input or {})
            call_id = (
                (item.get("call_id") or item.get("id") or "")
                if isinstance(item, dict)
                else (getattr(item, "call_id", "") or getattr(item, "id", "") or "")
            )
            fn_name = item.get("name", "") if isinstance(item, dict) else (getattr(item, "name", "") or "")
            tool_calls.append(
                CompatToolCall(
                    id=call_id,
                    function=CompatToolFunction(
                        name=fn_name,
                        arguments=str(raw_arguments or "{}"),
                    ),
                )
            )
            continue
        if item_type != "message":
            continue
        item_content = item.get("content", []) if isinstance(item, dict) else (getattr(item, "content", []) or [])
        for part in item_content or []:
            part_type = part.get("type", "") if isinstance(part, dict) else (getattr(part, "type", "") or "")
            if part_type in {"output_text", "text"}:
                part_text = part.get("text", "") if isinstance(part, dict) else (getattr(part, "text", "") or "")
                text_parts.append(part_text or "")
    return CompatAssistantMessage(content="".join(text_parts), tool_calls=tool_calls)


class HTTPStatusError(RuntimeError):
    """A RuntimeError that carries the HTTP status code of a failed request."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def is_retryable_error(exc: BaseException) -> bool:
    """Return True when a failed model call may succeed if it is tried again.

    An HTTP status of 408, 429 or 5xx is retryable. Any other 4xx, such as 400
    or 401, is permanent, because the same request will fail again. An error
    without a status, such as a connection failure or a timeout, is retryable.
    """
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return status in {408, 429} or status >= 500
    return True
