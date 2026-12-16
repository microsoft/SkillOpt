"""Persistent Codex app-server workers for repeated non-interactive turns."""
from __future__ import annotations

import atexit
import json
import mimetypes
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any


def extract_turn_result(
    events: list[dict[str, Any]],
) -> tuple[str, dict[str, int]]:
    """Extract the final agent message and last-turn token usage."""
    completed_text = ""
    deltas: dict[str, str] = {}
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    final_error = ""

    for event in events:
        method = event.get("method")
        params = event.get("params", {}) or {}
        if method == "item/agentMessage/delta":
            item_id = str(params.get("itemId", "") or "")
            deltas[item_id] = deltas.get(item_id, "") + str(params.get("delta", "") or "")
        elif method == "item/completed":
            item = params.get("item", {}) or {}
            if item.get("type") == "agentMessage":
                completed_text = str(item.get("text", "") or completed_text)
        elif method == "thread/tokenUsage/updated":
            last = (params.get("tokenUsage", {}) or {}).get("last", {}) or {}
            usage = {
                "prompt_tokens": int(last.get("inputTokens", 0) or 0),
                "completion_tokens": int(last.get("outputTokens", 0) or 0),
                "total_tokens": int(last.get("totalTokens", 0) or 0),
            }
        elif method == "turn/completed":
            turn = params.get("turn", {}) or {}
            if turn.get("status") == "failed":
                final_error = str((turn.get("error", {}) or {}).get("message", "") or "")

    if final_error:
        raise RuntimeError(final_error)
    text = completed_text.strip()
    if not text:
        text = "".join(deltas.values()).strip()
    if not text:
        raise RuntimeError("Codex app-server returned an empty final message")
    return text, usage


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_content_text(item) for item in value)
    if isinstance(value, dict):
        for key in ("text", "summary", "content", "message"):
            if key in value:
                return _content_text(value[key])
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value or "")


def format_app_server_trace(
    events: list[dict[str, Any]],
    *,
    prompt: str,
    usage: dict[str, int],
    sandbox: str,
    effort: str | None,
) -> str:
    """Render app-server events in the marker format used by Codex trace readers."""
    lines = [f"sandbox: {sandbox}"]
    if effort:
        lines.append(f"reasoning effort: {effort}")
    lines.extend(["user", prompt.strip()])

    for event in events:
        if event.get("method") != "item/completed":
            continue
        item = (event.get("params", {}) or {}).get("item", {}) or {}
        item_type = str(item.get("type", "") or "")
        if item_type == "reasoning":
            text = _content_text(item.get("summary") or item.get("content") or "")
            if text.strip():
                lines.extend(["codex", f"[reasoning]\n{text.strip()}"])
            continue
        if item_type == "agentMessage":
            text = str(item.get("text", "") or "").strip()
            if text:
                lines.extend(["codex", text])
            continue
        if item_type == "commandExecution":
            command = str(item.get("command", "") or "").strip()
            status = str(item.get("status", "") or "")
            outcome = "succeeded" if status == "completed" else status or "unknown"
            output = str(item.get("aggregatedOutput", "") or "").strip()
            lines.extend(["exec", command, outcome])
            if output:
                lines.append(output)
            continue
        if item_type in {"mcpToolCall", "dynamicToolCall"}:
            server = str(item.get("server", "") or "").strip()
            tool = str(item.get("tool", "") or "").strip()
            arguments = item.get("arguments", {})
            command = ".".join(part for part in (server, tool) if part)
            if not command:
                command = item_type
            command = f"{command} {json.dumps(arguments, ensure_ascii=False, sort_keys=True)}"
            status = str(item.get("status", "") or "")
            outcome = "succeeded" if status == "completed" else status or "unknown"
            result = item.get("error") or item.get("result") or item.get("contentItems") or ""
            lines.extend(["exec", command.strip(), outcome])
            rendered = _content_text(result).strip()
            if rendered:
                lines.append(rendered)
            continue
        if item_type == "fileChange":
            changes = item.get("changes") or []
            command = "apply patch: " + ", ".join(
                str(change.get("path", ""))
                for change in changes
                if isinstance(change, dict)
            )
            status = str(item.get("status", "") or "")
            outcome = "succeeded" if status == "completed" else status or "unknown"
            lines.extend(["exec", command, outcome])

    lines.extend(["tokens used", str(int(usage.get("total_tokens", 0) or 0))])
    return "\n".join(lines).strip() + "\n"


class CodexAppServerWorker:
    """One app-server process that executes one turn at a time."""

    def __init__(
        self,
        *,
        command: list[str],
        cwd: str,
        startup_timeout: float = 30.0,
    ) -> None:
        self.command = list(command)
        self.cwd = cwd
        self.startup_timeout = startup_timeout
        self._messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._pending: deque[dict[str, Any]] = deque()
        self._stderr: deque[str] = deque(maxlen=40)
        self._faulted = False
        self._next_id = 1
        self._process = subprocess.Popen(
            self.command,
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        self._reader = threading.Thread(
            target=self._read_stdout,
            name="codex-app-server-stdout",
            daemon=True,
        )
        self._stderr_reader = threading.Thread(
            target=self._read_stderr,
            name="codex-app-server-stderr",
            daemon=True,
        )
        self._reader.start()
        self._stderr_reader.start()
        self._initialize()

    def _initialize(self) -> None:
        self._request(
            "initialize",
            {
                "clientInfo": {
                    "name": "skillopt",
                    "title": "SkillOpt",
                    "version": "0.2.0",
                },
                "capabilities": {
                    "experimentalApi": True,
                    "requestAttestation": False,
                },
            },
            self.startup_timeout,
        )

    def _read_stdout(self) -> None:
        assert self._process.stdout is not None
        try:
            for raw_line in self._process.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._messages.put(payload)
        finally:
            self._messages.put(None)

    def _read_stderr(self) -> None:
        assert self._process.stderr is not None
        for raw_line in self._process.stderr:
            line = raw_line.strip()
            if line:
                self._stderr.append(line)

    def _write(self, payload: dict[str, Any]) -> None:
        if self._faulted or self._process.poll() is not None:
            raise RuntimeError("Codex app-server process is not running")
        assert self._process.stdin is not None
        self._process.stdin.write(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        )
        self._process.stdin.flush()

    def _read_message(self, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Codex app-server timed out")
        try:
            message = self._messages.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError("Codex app-server timed out") from exc
        if message is None:
            detail = "\n".join(self._stderr)
            raise RuntimeError(detail or "Codex app-server exited unexpectedly")
        return message

    def _request(
        self,
        method: str,
        params: dict[str, Any],
        timeout: float | None,
    ) -> dict[str, Any]:
        request_id = self._next_id
        self._next_id += 1
        self._write({"method": method, "id": request_id, "params": params})
        deadline = time.monotonic() + (timeout or 300.0)
        while True:
            message = self._read_message(deadline)
            if message.get("id") == request_id:
                if message.get("error") is not None:
                    raise RuntimeError(str(message["error"]))
                return message.get("result", {}) or {}
            self._pending.append(message)

    def _next_notification(self, timeout: float) -> dict[str, Any]:
        if self._pending:
            return self._pending.popleft()
        return self._read_message(time.monotonic() + timeout)

    def run_turn_with_trace(
        self,
        *,
        model: str,
        prompt: str,
        cwd: str | None = None,
        attachments: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        effort: str | None = None,
        timeout: float | None = None,
        approval_policy: str = "never",
        sandbox: str = "read-only",
    ) -> tuple[str, dict[str, int], str]:
        timeout_value = timeout or 300.0
        with tempfile.TemporaryDirectory(prefix="skillopt_codex_app_") as temp_dir:
            image_paths = []
            for index, attachment in enumerate(attachments or [], 1):
                path = attachment.get("path")
                if path:
                    image_paths.append(str(path))
                    continue
                suffix = (
                    mimetypes.guess_extension(
                        str(attachment.get("mime", "image/png"))
                    )
                    or ".png"
                )
                image_path = os.path.join(temp_dir, f"image_{index}{suffix}")
                with open(image_path, "wb") as handle:
                    handle.write(attachment.get("bytes", b"") or b"")
                image_paths.append(image_path)

            thread_id = self.start_thread(
                model=model,
                cwd=cwd,
                approval_policy=approval_policy,
                sandbox=sandbox,
                timeout=timeout_value,
            )
            user_input: list[dict[str, Any]] = [
                {"type": "text", "text": prompt, "text_elements": []}
            ]
            user_input.extend(
                {"type": "localImage", "path": path}
                for path in image_paths
            )
            turn_params: dict[str, Any] = {
                "threadId": thread_id,
                "input": user_input,
            }
            if output_schema is not None:
                turn_params["outputSchema"] = output_schema
            if effort and effort != "none":
                turn_params["effort"] = effort
            turn_result = self._request(
                "turn/start",
                turn_params,
                timeout_value,
            )
            turn_id = str((turn_result.get("turn", {}) or {}).get("id", ""))
            if not turn_id:
                raise RuntimeError("Codex app-server did not return a turn id")

            deadline = time.monotonic() + timeout_value
            events: list[dict[str, Any]] = []
            while time.monotonic() < deadline:
                event = self._next_notification(
                    max(0.1, deadline - time.monotonic())
                )
                params = event.get("params", {}) or {}
                event_thread_id = str(params.get("threadId", "") or "")
                event_turn_id = str(
                    params.get("turnId", "")
                    or (params.get("turn", {}) or {}).get("id", "")
                )
                if event_thread_id and event_thread_id != thread_id:
                    continue
                if event_turn_id and event_turn_id != turn_id:
                    continue
                events.append(event)
                if event.get("method") == "turn/completed":
                    if not event_thread_id or event_thread_id == thread_id:
                        text, usage = extract_turn_result(events)
                        return (
                            text,
                            usage,
                            format_app_server_trace(
                                events,
                                prompt=prompt,
                                usage=usage,
                                sandbox=sandbox,
                                effort=effort,
                            ),
                        )
            try:
                self._request(
                    "turn/interrupt",
                    {"threadId": thread_id, "turnId": turn_id},
                    10,
                )
            except Exception:
                pass
            raise TimeoutError(f"Codex app-server timed out after {timeout_value}s")

    def run_turn(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        text, usage, _trace = self.run_turn_with_trace(**kwargs)
        return text, usage

    def start_thread(
        self,
        *,
        model: str,
        cwd: str | None = None,
        approval_policy: str = "never",
        sandbox: str = "read-only",
        timeout: float = 30.0,
    ) -> str:
        """Create one ephemeral thread on the persistent process."""
        thread_result = self._request(
            "thread/start",
            {
                "model": model,
                "cwd": cwd or self.cwd,
                "approvalPolicy": approval_policy,
                "sandbox": sandbox,
                "ephemeral": True,
            },
            timeout,
        )
        thread_id = str((thread_result.get("thread", {}) or {}).get("id", ""))
        if not thread_id:
            raise RuntimeError("Codex app-server did not return a thread id")
        return thread_id

    def healthy(self) -> bool:
        return not self._faulted and self._process.poll() is None

    def close(self) -> None:
        self._faulted = True
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2)


class CodexAppServerPool:
    """Bounded pool of idle app-server workers."""

    def __init__(
        self,
        *,
        size: int,
        worker_factory: Callable[..., Any] | None = None,
        worker_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if size < 1:
            raise ValueError("size must be positive")
        self.size = size
        self._worker_factory = worker_factory or CodexAppServerWorker
        self._worker_kwargs = worker_kwargs or {}
        self._available: queue.LifoQueue[Any] = queue.LifoQueue()
        self._created = 0
        self._lock = threading.Lock()
        self._closed = False

    def _acquire(self) -> Any:
        with self._lock:
            if self._closed:
                raise RuntimeError("Codex app-server pool is closed")
        try:
            worker = self._available.get_nowait()
        except queue.Empty:
            with self._lock:
                if self._created < self.size:
                    self._created += 1
                    try:
                        return self._worker_factory(**self._worker_kwargs)
                    except BaseException:
                        self._created -= 1
                        raise
            worker = self._available.get()
        if worker.healthy():
            return worker
        self._discard(worker)
        return self._acquire()

    def _release(self, worker: Any) -> None:
        if worker.healthy() and not self._closed:
            self._available.put(worker)
        else:
            self._discard(worker)

    def _discard(self, worker: Any) -> None:
        try:
            worker.close()
        finally:
            with self._lock:
                self._created = max(0, self._created - 1)

    def run_turn(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        worker = self._acquire()
        try:
            result = worker.run_turn(**kwargs)
        except BaseException:
            self._discard(worker)
            raise
        else:
            self._release(worker)
            return result

    def run_turn_with_trace(self, **kwargs: Any) -> tuple[str, dict[str, int], str]:
        worker = self._acquire()
        try:
            result = worker.run_turn_with_trace(**kwargs)
        except BaseException:
            self._discard(worker)
            raise
        else:
            self._release(worker)
            return result

    def close(self) -> None:
        workers = []
        while True:
            try:
                workers.append(self._available.get_nowait())
            except queue.Empty:
                break
        with self._lock:
            self._closed = True
            self._created = 0
        for worker in workers:
            worker.close()


_POOL_LOCK = threading.Lock()
_POOL_KEY: tuple[tuple[str, ...], str, int, str] | None = None
_POOL: CodexAppServerPool | None = None


def _get_pool(
    command: list[str],
    cwd: str,
    size: int,
) -> CodexAppServerPool:
    global _POOL, _POOL_KEY
    codex_home = os.environ.get("CODEX_HOME", "")
    key = (tuple(command), cwd, size, codex_home)
    with _POOL_LOCK:
        if _POOL is not None and _POOL_KEY != key:
            _POOL.close()
            _POOL = None
        if _POOL is None:
            _POOL = CodexAppServerPool(
                size=size,
                worker_kwargs={"command": command, "cwd": cwd},
            )
            _POOL_KEY = key
        return _POOL


def run_codex_app_turn(
    *,
    model: str,
    prompt: str,
    attachments: list[dict[str, Any]] | None,
    output_schema: dict[str, Any] | None,
    effort: str | None,
    timeout: int | None,
    cwd: str,
    worker_cwd: str | None = None,
    include_trace: bool = False,
) -> tuple[str, dict[str, int]] | tuple[str, dict[str, int], str]:
    from skillopt.model.backend_config import (
        build_codex_exec_cli_config_overrides,
        get_codex_exec_config,
    )

    config = get_codex_exec_config()
    command = [
        str(config.get("path") or "codex"),
        "app-server",
        "--stdio",
    ]
    for override in build_codex_exec_cli_config_overrides(config):
        command.extend(["-c", override])
    size = max(1, int(config.get("app_server_workers", 4) or 4))
    pool = _get_pool(command, worker_cwd or cwd, size)
    kwargs = dict(
        model=model,
        prompt=prompt,
        cwd=cwd,
        attachments=attachments,
        output_schema=output_schema,
        effort=effort,
        timeout=timeout,
        approval_policy=str(config.get("approval_policy") or "never"),
        sandbox=str(config.get("sandbox") or "read-only"),
    )
    if include_trace:
        return pool.run_turn_with_trace(**kwargs)
    return pool.run_turn(**kwargs)


def close_codex_app_server_pool() -> None:
    global _POOL, _POOL_KEY
    with _POOL_LOCK:
        if _POOL is not None:
            _POOL.close()
        _POOL = None
        _POOL_KEY = None


atexit.register(close_codex_app_server_pool)
