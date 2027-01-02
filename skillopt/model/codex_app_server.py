"""Persistent Codex app-server workers for repeated non-interactive turns."""
from __future__ import annotations

import atexit
import json
import mimetypes
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

CODEX_APP_SERVER_MIN_VERSION = (0, 147, 0)
CODEX_APP_SERVER_MAX_VERSION = (0, 148, 0)
CODEX_APP_SERVER_SUPPORTED_RANGE = ">=0.147.0,<0.148.0"

_VERSION_RE = re.compile(r"^codex(?:-cli)? (\d+)\.(\d+)\.(\d+)$")
_CLI_VERSION_PROBE_TIMEOUT_SECONDS = 10.0
_CLI_VERSION_CACHE: dict[str, tuple[int, int, int]] = {}
_CLI_VERSION_CACHE_LOCK = threading.Lock()
# Ephemeral threads stay loaded in Codex 0.147, so periodically recycle workers.
_MAX_TURNS_PER_WORKER = 50


class UnsupportedCodexAppServerVersion(RuntimeError):
    """Raised before a turn starts when the CLI protocol is not pinned."""


class CodexAppServerTurnStartedError(RuntimeError):
    """A failure after turn/start was written; callers must not replay it."""

    app_server_turn_started = True

    def __init__(self, message: str, *, partial_trace: str = "") -> None:
        super().__init__(message)
        self.partial_trace = partial_trace


def _has_started_turn(exc: BaseException) -> bool:
    return bool(getattr(exc, "app_server_turn_started", False))


def is_codex_app_server_turn_started_error(exc: BaseException) -> bool:
    """Return whether turn/start may have reached the app-server."""
    return _has_started_turn(exc)


def _parse_cli_version(output: str) -> tuple[int, int, int] | None:
    lines = (output or "").splitlines()
    if not lines:
        return None
    match = _VERSION_RE.fullmatch(lines[0])
    if match is None:
        return None
    return tuple(int(part) for part in match.groups())


def _read_codex_cli_version(
    executable: str,
    *,
    timeout: float,
) -> tuple[int, int, int] | None:
    with _CLI_VERSION_CACHE_LOCK:
        cached = _CLI_VERSION_CACHE.get(executable)
    if cached is not None:
        return cached
    if timeout <= 0:
        return None
    try:
        proc = subprocess.run(
            [executable, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=min(_CLI_VERSION_PROBE_TIMEOUT_SECONDS, timeout),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    version = _parse_cli_version(f"{proc.stdout}\n{proc.stderr}")
    if version is not None:
        with _CLI_VERSION_CACHE_LOCK:
            _CLI_VERSION_CACHE[executable] = version
    return version


def _validate_codex_cli_version(
    executable: str,
    *,
    timeout: float,
) -> tuple[int, int, int]:
    version = _read_codex_cli_version(executable, timeout=timeout)
    if version is None:
        raise UnsupportedCodexAppServerVersion(
            "Could not determine the Codex CLI version for the experimental "
            f"app-server transport; supported range is {CODEX_APP_SERVER_SUPPORTED_RANGE}"
        )
    if not (
        CODEX_APP_SERVER_MIN_VERSION
        <= version
        < CODEX_APP_SERVER_MAX_VERSION
    ):
        rendered = ".".join(str(part) for part in version)
        raise UnsupportedCodexAppServerVersion(
            f"Codex CLI {rendered} is outside the pinned app-server compatibility "
            f"range {CODEX_APP_SERVER_SUPPORTED_RANGE}"
        )
    return version


def _last_token_counts(events: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, Any] = {}
    for event in events:
        if event.get("method") != "thread/tokenUsage/updated":
            continue
        params = event.get("params", {}) or {}
        token_usage = params.get("tokenUsage", {}) or {}
        counts = token_usage.get("total") or token_usage.get("last") or {}
    return counts


def _extract_turn_usage(events: list[dict[str, Any]]) -> dict[str, int]:
    counts = _last_token_counts(events)
    prompt_tokens = int(counts.get("inputTokens", 0) or 0)
    completion_tokens = int(counts.get("outputTokens", 0) or 0)
    total_tokens = int(counts.get("totalTokens", 0) or 0)
    if not total_tokens:
        total_tokens = prompt_tokens + completion_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def extract_turn_result(
    events: list[dict[str, Any]],
) -> tuple[str, dict[str, int]]:
    """Extract the final agent message and last-turn token usage."""
    completed_text = ""
    deltas: dict[str, str] = {}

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
        elif method == "turn/completed":
            turn = params.get("turn", {}) or {}
            status = str(turn.get("status", "") or "")
            if status != "completed":
                detail = str(
                    (turn.get("error", {}) or {}).get("message", "") or ""
                ).strip()
                if status == "failed":
                    raise RuntimeError(detail or "Codex app-server turn failed")
                if status == "interrupted":
                    raise RuntimeError("Codex app-server turn was interrupted")
                raise RuntimeError(
                    f"Codex app-server turn ended with status {status or 'unknown'}"
                )
    text = completed_text.strip()
    if not text:
        text = "".join(deltas.values()).strip()
    if not text:
        raise RuntimeError("Codex app-server returned an empty final message")
    return text, _extract_turn_usage(events)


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

    stream_methods = {
        "item/agentMessage/delta": "agentMessage",
        "item/plan/delta": "plan",
        "item/reasoning/summaryTextDelta": "reasoning",
        "item/reasoning/textDelta": "reasoning",
    }
    streamed_order: list[tuple[str, str]] = []
    streamed_text: dict[tuple[str, str], list[str]] = {}
    completed_stream_ids: set[str] = set()

    for event in events:
        method = str(event.get("method", "") or "")
        params = event.get("params", {}) or {}
        stream_type = stream_methods.get(method)
        if stream_type is not None:
            item_id = str(params.get("itemId", "") or "")
            key = (stream_type, item_id)
            if key not in streamed_text:
                streamed_order.append(key)
                streamed_text[key] = []
            streamed_text[key].append(str(params.get("delta", "") or ""))
            continue
        if method != "item/completed":
            continue
        item = params.get("item", {}) or {}
        item_id = str(item.get("id", "") or "")
        item_type = str(item.get("type", "") or "")
        if item_type == "reasoning":
            text = _content_text(item.get("summary") or item.get("content") or "")
            if text.strip():
                lines.extend(["codex", f"[reasoning]\n{text.strip()}"])
                if item_id:
                    completed_stream_ids.add(item_id)
            continue
        if item_type == "agentMessage":
            text = str(item.get("text", "") or "").strip()
            if text:
                lines.extend(["codex", text])
                if item_id:
                    completed_stream_ids.add(item_id)
            continue
        if item_type == "plan":
            text = str(item.get("text", "") or "").strip()
            if text:
                lines.extend(["codex", f"[plan]\n{text}"])
                if item_id:
                    completed_stream_ids.add(item_id)
            continue
        if item_type == "webSearch":
            query = str(item.get("query", "") or "").strip()
            action = item.get("action")
            if not query and action:
                query = _content_text(action).strip()
            lines.extend(["exec", f"web_search: {query or '(unknown query)'}", "succeeded"])
            results = item.get("results")
            rendered_results = _content_text(results).strip()
            if rendered_results:
                lines.append(rendered_results)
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
            continue
        if item_type == "collabAgentToolCall":
            tool = str(item.get("tool", "") or "").strip() or item_type
            prompt = str(item.get("prompt", "") or "").strip()
            command = f"{tool} {prompt}".strip()
            status = str(item.get("status", "") or "")
            outcome = "succeeded" if status == "completed" else status or "unknown"
            lines.extend(["exec", command, outcome])
            states = item.get("agentsStates")
            rendered_states = _content_text(states).strip()
            if rendered_states:
                lines.append(rendered_states)
            continue
        if item_type == "subAgentActivity":
            kind = str(item.get("kind", "") or "activity").strip()
            agent_path = str(item.get("agentPath", "") or "").strip()
            lines.extend(["codex", f"[subagent {kind}] {agent_path}".strip()])
            continue
        if item_type == "contextCompaction":
            lines.extend(["codex", "[context compaction]"])

    for stream_type, item_id in streamed_order:
        if item_id in completed_stream_ids:
            continue
        text = "".join(streamed_text[(stream_type, item_id)]).strip()
        if not text:
            continue
        if stream_type == "reasoning":
            lines.extend(["codex", f"[reasoning]\n{text}"])
        elif stream_type == "plan":
            lines.extend(["codex", f"[plan]\n{text}"])
        else:
            lines.extend(["codex", text])

    counts = _last_token_counts(events)
    if counts:
        input_tokens = int(counts.get("inputTokens", 0) or 0)
        cached_input_tokens = int(counts.get("cachedInputTokens", 0) or 0)
        output_tokens = int(counts.get("outputTokens", 0) or 0)
        trace_tokens = max(0, input_tokens - cached_input_tokens) + output_tokens
    else:
        trace_tokens = int(usage.get("total_tokens", 0) or 0)
    lines.extend(["tokens used", f"{trace_tokens:,}"])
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
        startup_deadline = time.monotonic() + max(0.0, startup_timeout)
        self._messages: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._pending: deque[dict[str, Any]] = deque()
        self._stderr: deque[str] = deque(maxlen=40)
        self._faulted = False
        self._write_blocked = False
        self._next_id = 1
        self._completed_turns = 0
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
        try:
            self._reader.start()
            self._stderr_reader.start()
            self._initialize(startup_deadline)
        except BaseException:
            # A failed initialize request must not leave an untracked process
            # (or its reader threads) behind in the shared pool.
            self.close(deadline=startup_deadline)
            raise

    def _initialize(self, deadline: float) -> None:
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
            deadline,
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

    def _write_by(self, deadline: float, payload: dict[str, Any]) -> None:
        """Write, but give up at the deadline if the server stopped reading."""
        if self._write_blocked:
            raise TimeoutError("Codex app-server timed out")
        errors: list[BaseException] = []

        def send() -> None:
            try:
                self._write(payload)
            except BaseException as exc:  # noqa: BLE001 - re-raised below
                errors.append(exc)

        writer = threading.Thread(target=send, daemon=True)
        writer.start()
        writer.join(max(0.0, deadline - time.monotonic()))
        if writer.is_alive():
            self._write_blocked = True
            raise TimeoutError("Codex app-server timed out")
        if errors:
            raise errors[0]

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

    @staticmethod
    def _is_server_request(message: dict[str, Any]) -> bool:
        return message.get("id") is not None and bool(message.get("method"))

    def _answer_server_request(
        self,
        message: dict[str, Any],
        *,
        deadline: float | None = None,
    ) -> None:
        """Explicitly decline interactive requests from a non-interactive turn."""
        request_id = message["id"]
        method = str(message.get("method", "") or "")

        def respond(payload: dict[str, Any]) -> None:
            if deadline is None:
                self._write(payload)
            else:
                self._write_by(deadline, payload)

        if method in {
            "item/commandExecution/requestApproval",
            "item/fileChange/requestApproval",
        }:
            respond({"id": request_id, "result": {"decision": "decline"}})
            return
        if method in {"applyPatchApproval", "execCommandApproval"}:
            respond(
                {
                    "id": request_id,
                    "result": {
                        "decision": {
                            "denied": {
                                "rejection": (
                                    "SkillOpt app-server transport is non-interactive"
                                )
                            }
                        }
                    },
                }
            )
            return
        if method == "mcpServer/elicitation/request":
            respond({"id": request_id, "result": {"action": "decline"}})
            return
        respond(
            {
                "id": request_id,
                "error": {
                    "code": -32001,
                    "message": (
                        "SkillOpt's non-interactive app-server transport "
                        f"declined {method or 'a server request'}"
                    ),
                },
            }
        )

    def _request(
        self,
        method: str,
        params: dict[str, Any],
        deadline: float,
        *,
        protect_after_write: bool = False,
    ) -> dict[str, Any]:
        request_id = self._next_id
        self._next_id += 1
        try:
            # For turn/start, even a partially written request is ambiguous:
            # the server may have accepted it before losing the response.
            self._write_by(
                deadline,
                {"method": method, "id": request_id, "params": params},
            )
            while True:
                message = self._read_message(deadline)
                if self._is_server_request(message):
                    self._answer_server_request(message, deadline=deadline)
                    continue
                if message.get("id") == request_id:
                    if message.get("error") is not None:
                        raise RuntimeError(str(message["error"]))
                    return message.get("result", {}) or {}
                self._pending.append(message)
        except CodexAppServerTurnStartedError:
            raise
        except Exception as exc:
            if protect_after_write:
                raise CodexAppServerTurnStartedError(
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            raise

    def _next_notification(self, deadline: float) -> dict[str, Any]:
        while True:
            if self._pending:
                message = self._pending.popleft()
            else:
                message = self._read_message(deadline)
            if self._is_server_request(message):
                self._answer_server_request(message, deadline=deadline)
                continue
            return message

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
        deadline: float | None = None,
        approval_policy: str = "never",
        sandbox: str = "read-only",
        include_trace: bool = True,
    ) -> tuple[str, dict[str, int], str]:
        overall_deadline = (
            deadline
            if deadline is not None
            else time.monotonic() + (timeout or 300.0)
        )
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
                deadline=overall_deadline,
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
            if effort is not None and str(effort).strip():
                turn_params["effort"] = str(effort).strip()
            pending_before = len(self._pending)
            try:
                turn_result = self._request(
                    "turn/start",
                    turn_params,
                    overall_deadline,
                    protect_after_write=True,
                )
            except CodexAppServerTurnStartedError as exc:
                if not include_trace:
                    raise
                early_events = list(self._pending)[pending_before:]
                if not early_events:
                    raise
                partial_trace = format_app_server_trace(
                    early_events,
                    prompt=prompt,
                    usage=_extract_turn_usage(early_events),
                    sandbox=sandbox,
                    effort=effort,
                )
                raise CodexAppServerTurnStartedError(
                    str(exc),
                    partial_trace=partial_trace,
                ) from exc
            events: list[dict[str, Any]] = []
            try:
                turn_id = str((turn_result.get("turn", {}) or {}).get("id", ""))
                if not turn_id:
                    raise RuntimeError("Codex app-server did not return a turn id")

                while time.monotonic() < overall_deadline:
                    event = self._next_notification(overall_deadline)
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
                            self._completed_turns += 1
                            trace = ""
                            if include_trace:
                                trace = format_app_server_trace(
                                    events,
                                    prompt=prompt,
                                    usage=usage,
                                    sandbox=sandbox,
                                    effort=effort,
                                )
                            return (
                                text,
                                usage,
                                trace,
                            )
                raise TimeoutError(
                    f"Codex app-server timed out after {timeout or 300.0}s"
                )
            except Exception as exc:
                if isinstance(exc, TimeoutError):
                    # Do not spend a second timeout waiting for an interrupt
                    # acknowledgement after the call's one deadline has passed.
                    try:
                        interrupt_id = self._next_id
                        self._next_id += 1
                        self._write_by(
                            overall_deadline,
                            {
                                "id": interrupt_id,
                                "method": "turn/interrupt",
                                "params": {
                                    "threadId": thread_id,
                                    "turnId": turn_id,
                                },
                            }
                        )
                    except Exception:
                        pass
                if isinstance(exc, CodexAppServerTurnStartedError):
                    raise
                partial_trace = ""
                if include_trace and events:
                    partial_trace = format_app_server_trace(
                        events,
                        prompt=prompt,
                        usage=_extract_turn_usage(events),
                        sandbox=sandbox,
                        effort=effort,
                    )
                raise CodexAppServerTurnStartedError(
                    f"{type(exc).__name__}: {exc}",
                    partial_trace=partial_trace,
                ) from exc

    def run_turn(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        kwargs["include_trace"] = False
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
        deadline: float | None = None,
    ) -> str:
        """Create one ephemeral thread on the persistent process."""
        request_deadline = (
            deadline
            if deadline is not None
            else time.monotonic() + timeout
        )
        thread_result = self._request(
            "thread/start",
            {
                "model": model,
                "cwd": cwd or self.cwd,
                "approvalPolicy": approval_policy,
                "sandbox": sandbox,
                "ephemeral": True,
            },
            request_deadline,
        )
        thread_id = str((thread_result.get("thread", {}) or {}).get("id", ""))
        if not thread_id:
            raise RuntimeError("Codex app-server did not return a thread id")
        return thread_id

    def healthy(self) -> bool:
        return not self._faulted and self._process.poll() is None

    def reusable(self) -> bool:
        return self._completed_turns < _MAX_TURNS_PER_WORKER

    def _wait_for_exit(self, timeout: float) -> bool:
        try:
            self._process.wait(timeout=max(0.0, timeout))
        except subprocess.TimeoutExpired:
            return False
        return self._process.poll() is not None

    def close(
        self,
        *,
        force: bool = False,
        deadline: float | None = None,
    ) -> None:
        self._faulted = True
        if not self._write_blocked and self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except OSError:
                pass
        if self._process.poll() is None:
            wait_budget = (
                2.0
                if deadline is None
                else min(2.0, max(0.0, deadline - time.monotonic()))
            )
            if force:
                self._process.kill()
                if deadline is None:
                    self._wait_for_exit(2.0)
            else:
                self._process.terminate()
                if not self._wait_for_exit(wait_budget):
                    self._process.kill()
                    if deadline is None:
                        self._wait_for_exit(2.0)
        stream_threads = (
            (self._process.stdout, getattr(self, "_reader", None)),
            (self._process.stderr, getattr(self, "_stderr_reader", None)),
        )
        for stream, reader in stream_threads:
            if (
                reader is not None
                and reader is not threading.current_thread()
                and reader.is_alive()
            ):
                reader_budget = (
                    0.5
                    if deadline is None
                    else min(0.5, max(0.0, deadline - time.monotonic()))
                )
                reader.join(timeout=reader_budget)
            # TextIOWrapper.close() can block if another thread is still in
            # readline(); only close streams whose reader has already exited.
            if stream is not None and (reader is None or not reader.is_alive()):
                try:
                    stream.close()
                except OSError:
                    pass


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
        self._idle: list[Any] = []
        self._orphaned: list[Any] = []
        self._created = 0
        self._condition = threading.Condition()
        self._closed = False

    def _reap_orphans_locked(self) -> None:
        if not self._orphaned:
            return
        alive: list[Any] = []
        for worker in self._orphaned:
            try:
                healthy = worker.healthy()
            except Exception:
                healthy = True
            if healthy:
                alive.append(worker)
            else:
                self._created = max(0, self._created - 1)
        if len(alive) != len(self._orphaned):
            self._orphaned = alive
            self._condition.notify_all()

    def _acquire(self, deadline: float) -> Any:
        while True:
            stale = None
            with self._condition:
                self._reap_orphans_locked()
                while self._idle:
                    candidate = self._idle.pop()
                    if candidate.healthy():
                        return candidate
                    self._created = max(0, self._created - 1)
                    stale = candidate
                    break
                if stale is None:
                    if self._closed:
                        raise RuntimeError("Codex app-server pool is closed")
                    if self._created < self.size:
                        if deadline <= time.monotonic():
                            raise TimeoutError(
                                "Codex app-server call timed out before worker startup"
                            )
                        self._created += 1
                        factory = self._worker_factory
                        kwargs = dict(self._worker_kwargs)
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            "Timed out waiting for a Codex app-server worker"
                        )
                    self._condition.wait(remaining)
                    continue
            # Closing a dead worker can block; never do it under the pool lock.
            try:
                stale.close()
            except Exception:
                pass
            with self._condition:
                self._condition.notify_all()

        # Starting initialize can also block. Reserve a slot under the lock but
        # perform process creation and initialize outside it.
        if factory is CodexAppServerWorker:
            kwargs["startup_timeout"] = max(0.001, deadline - time.monotonic())
        try:
            worker = factory(**kwargs)
        except BaseException:
            with self._condition:
                self._created = max(0, self._created - 1)
                self._condition.notify_all()
            raise

        with self._condition:
            closed = self._closed
            if closed:
                self._created = max(0, self._created - 1)
                self._condition.notify_all()
        if closed:
            worker.close()
            raise RuntimeError("Codex app-server pool is closed")
        return worker

    def _release(self, worker: Any, *, deadline: float | None = None) -> None:
        reusable = getattr(worker, "reusable", None)
        with self._condition:
            self._reap_orphans_locked()
            if (
                not self._closed
                and worker.healthy()
                and (reusable is None or reusable())
            ):
                self._idle.append(worker)
                self._condition.notify()
                return
        self._discard(worker, deadline=deadline)

    def _discard(
        self,
        worker: Any,
        *,
        force: bool = False,
        deadline: float | None = None,
    ) -> None:
        closed = False
        try:
            if isinstance(worker, CodexAppServerWorker):
                worker.close(force=force, deadline=deadline)
            else:
                worker.close()
            closed = True
        except Exception:
            try:
                closed = not worker.healthy()
            except Exception:
                closed = False
        with self._condition:
            if closed:
                self._created = max(0, self._created - 1)
            else:
                self._orphaned.append(worker)
            self._condition.notify_all()

    def run_turn(self, **kwargs: Any) -> tuple[str, dict[str, int]]:
        deadline = kwargs.pop("_deadline", None)
        if deadline is None:
            deadline = time.monotonic() + float(kwargs.get("timeout") or 300)
        worker = self._acquire(deadline)
        kwargs["deadline"] = deadline
        try:
            result = worker.run_turn(**kwargs)
        except BaseException:
            self._discard(
                worker,
                force=time.monotonic() >= deadline,
                deadline=deadline,
            )
            raise
        else:
            self._release(worker, deadline=deadline)
            return result

    def run_turn_with_trace(self, **kwargs: Any) -> tuple[str, dict[str, int], str]:
        deadline = kwargs.pop("_deadline", None)
        if deadline is None:
            deadline = time.monotonic() + float(kwargs.get("timeout") or 300)
        worker = self._acquire(deadline)
        kwargs["deadline"] = deadline
        try:
            result = worker.run_turn_with_trace(**kwargs)
        except BaseException:
            self._discard(
                worker,
                force=time.monotonic() >= deadline,
                deadline=deadline,
            )
            raise
        else:
            self._release(worker, deadline=deadline)
            return result

    def close(self) -> None:
        with self._condition:
            self._closed = True
            workers = list(self._idle) + list(self._orphaned)
            self._idle.clear()
            self._orphaned.clear()
            self._created = max(0, self._created - len(workers))
            self._condition.notify_all()
        for worker in workers:
            try:
                worker.close()
            except Exception:
                if isinstance(worker, CodexAppServerWorker):
                    try:
                        worker.close(force=True)
                    except Exception:
                        pass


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
    sandbox: str | None = None,
    worker_cwd: str | None = None,
    include_trace: bool = False,
) -> tuple[str, dict[str, int]] | tuple[str, dict[str, int], str]:
    from skillopt.model.backend_config import (
        build_codex_exec_cli_config_overrides,
        get_codex_exec_config,
    )

    config = get_codex_exec_config()
    executable = str(config.get("path") or "codex")
    total_budget = float(timeout or 300)
    deadline = time.monotonic() + total_budget
    _validate_codex_cli_version(
        executable,
        timeout=min(total_budget, max(0.0, deadline - time.monotonic())),
    )
    command = [
        executable,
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
        sandbox=str(sandbox or config.get("sandbox") or "read-only"),
        approval_policy=str(config.get("approval_policy") or "never"),
        _deadline=deadline,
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
