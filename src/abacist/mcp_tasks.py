"""MCP Tasks extension ("io.modelcontextprotocol/tasks", protocol 2026-07-28) for Abacist.

A search tool call that is still running after a short time budget is handed back to the
client as a task, if the client declared the extension on that request. The client polls
`tasks/get` until the task is terminal and may stop it with `tasks/cancel`. Calls that
finish within the budget, and calls from clients without the extension, are answered
directly as before.

The search keeps running on its worker thread. Every search loop in the core passes a
checkpoint (`core.search_guard`), which counts the work for the status message and stops the
search with `SearchCancelled` once the task is cancelled, its time to live has run out, or
the server is shutting down.

Tasks live in memory, in this server process. They are lost when the server stops, which
for a stdio server is when the client disconnects. Task ids are random (192 bits) and act as
bearer tokens; there is no `tasks/list`.
"""
from __future__ import annotations

import asyncio
import secrets
import threading
import time
from datetime import datetime, timezone
from typing import Any

import mcp_types
from mcp.server.extension import Extension, MethodBinding
from mcp.shared.exceptions import MCPError
from mcp_types import methods as _methods
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel

from .core import SearchCancelled, search_guard

TASKS_ID = "io.modelcontextprotocol/tasks"
CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
MISSING_CLIENT_CAPABILITY = -32021
TERMINAL = frozenset({"completed", "failed", "cancelled"})
KEEP_AFTER_END_S = 60.0


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def declares_tasks(meta: Any) -> bool:
    """Did this request's `_meta` declare the tasks extension among the client capabilities?"""
    caps = meta.get(CLIENT_CAPABILITIES) if isinstance(meta, dict) else None
    extensions = caps.get("extensions") if isinstance(caps, dict) else None
    return isinstance(extensions, dict) and TASKS_ID in extensions


class Job:
    """One task: a tool call running in the background."""

    def __init__(self, tool: str, ttl_ms: int, poll_ms: int):
        self.id = secrets.token_urlsafe(24)
        self.tool = tool
        self.ttl_ms = ttl_ms
        self.poll_ms = poll_ms
        self.created = time.monotonic()
        self.created_at = self.updated_at = _now_iso()
        self.status = "working"
        self.message = f"{tool}: started"
        self.work = 0
        self.result: dict[str, Any] | None = None
        self.error: dict[str, Any] | None = None
        self.stop_reason: str | None = None
        self.settled: float | None = None
        self.runner: asyncio.Task[Any] | None = None
        self._stop = threading.Event()

    # -- called from the search thread
    def guard(self, n: int) -> None:
        self.work += n
        if self._stop.is_set():
            raise SearchCancelled(self.stop_reason or "stopped")
        if time.monotonic() - self.created > self.ttl_ms / 1000:
            self.stop("expired")
            raise SearchCancelled("expired")

    # -- called from the event loop
    def stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
        self._stop.set()

    def expired(self) -> bool:
        return time.monotonic() - self.created > self.ttl_ms / 1000

    def settle(self, status: str, *, result: dict[str, Any] | None = None, error: dict[str, Any] | None = None,
               message: str | None = None) -> None:
        if self.status in TERMINAL:
            return
        self.status, self.result, self.error = status, result, error
        self.message = message or self.message
        self.updated_at = _now_iso()
        self.settled = time.monotonic()

    def purgeable(self) -> bool:
        # Kept for a minute after it ends even past its time to live, so that a client polling
        # an expired task still sees why it failed.
        return (self.settled is not None and self.expired()
                and time.monotonic() - self.settled > KEEP_AFTER_END_S)

    def view(self) -> dict[str, Any]:
        """The task as `tasks/get` reports it (a DetailedTask)."""
        message = self.message
        if self.status == "working":
            doing = "stopping" if self.stop_reason else "searching"
            message = f"{self.tool}: {doing}, {self.work:,} search steps so far"
        out: dict[str, Any] = {"taskId": self.id, "status": self.status, "statusMessage": message,
                               "createdAt": self.created_at, "lastUpdatedAt": self.updated_at,
                               "ttlMs": self.ttl_ms, "pollIntervalMs": self.poll_ms}
        if self.status == "completed":
            out["result"] = self.result
        elif self.status == "failed":
            out["error"] = self.error
        return out


class TaskIdParams(mcp_types.RequestParams):
    task_id: str


class UpdateTaskParams(mcp_types.RequestParams):
    task_id: str
    input_responses: dict[str, Any]


def _error(code: int, message: str, data: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        out["data"] = data
    return out


def _wire_result(result: Any, version: str) -> dict[str, Any]:
    """The `tools/call` result as the client would have received it without a task."""
    dumped = (result.model_dump(by_alias=True, mode="json", exclude_none=True) if isinstance(result, BaseModel)
              else dict(result))
    if dumped.get("resultType", "complete") != "complete":
        raise ValueError(f"cannot deliver a {dumped['resultType']!r} result through a task")
    out = _methods.serialize_server_result("tools/call", version, dumped)
    out.setdefault("resultType", "complete")
    return out


class TasksExtension(Extension):
    """Hands slow search calls back as tasks and serves tasks/get, tasks/update, tasks/cancel.

    `task_after` is how long (seconds) a call may run before it becomes a task, `ttl_ms` how
    long a task lives from creation, `poll_ms` the suggested polling interval, and
    `max_running` how many tasks may run at once; beyond that, calls are answered directly.
    """

    identifier = TASKS_ID

    def __init__(self, tools: set[str], *, task_after: float = 2.0, ttl_ms: int = 3_600_000,
                 poll_ms: int = 1_000, max_running: int = 8):
        self.tool_names = set(tools)
        self.task_after = task_after
        self.ttl_ms = ttl_ms
        self.poll_ms = poll_ms
        self.max_running = max_running
        self.jobs: dict[str, Job] = {}

    # ------------------------------------------------------------ bookkeeping
    def _purge(self) -> None:
        for jid, job in list(self.jobs.items()):
            if job.purgeable():
                del self.jobs[jid]
            elif job.expired() and job.status not in TERMINAL:
                job.stop("expired")

    def running(self) -> int:
        return sum(1 for j in self.jobs.values() if j.status not in TERMINAL)

    def stop_all(self, reason: str = "the server is shutting down") -> None:
        for job in self.jobs.values():
            if job.status not in TERMINAL:
                job.stop(reason)

    def _finish(self, job: Job, version: str) -> None:
        runner = job.runner
        assert runner is not None
        if runner.cancelled():
            job.settle("failed", error=_error(INTERNAL_ERROR, "the server stopped before the search finished"),
                       message=f"{job.tool}: stopped with the server")
            return
        exc = runner.exception()
        if job.stop_reason == "cancelled":
            job.settle("cancelled", message=f"{job.tool}: cancelled after {job.work:,} search steps")
        elif job.stop_reason is not None:
            job.settle("failed", error=_error(INTERNAL_ERROR, f"the search was stopped: {job.stop_reason}"),
                       message=f"{job.tool}: stopped ({job.stop_reason}) after {job.work:,} search steps")
        elif isinstance(exc, MCPError):
            job.settle("failed", error=_error(exc.code, exc.message, exc.data), message=f"{job.tool}: failed")
        elif exc is not None:
            job.settle("failed", error=_error(INTERNAL_ERROR, "internal error"), message=f"{job.tool}: failed")
        else:
            try:
                result = _wire_result(runner.result(), version)
            except Exception:  # noqa: BLE001 - reported to the client as a failed task
                job.settle("failed", error=_error(INTERNAL_ERROR, "the tool returned a result that could not be delivered"),
                           message=f"{job.tool}: failed")
                return
            job.settle("completed", result=result, message=f"{job.tool}: finished after {job.work:,} search steps")

    # ------------------------------------------------------------ tools/call
    async def intercept_tool_call(self, params: Any, ctx: Any, call_next: Any) -> Any:
        if (params.name not in self.tool_names or ctx.protocol_version not in MODERN_PROTOCOL_VERSIONS
                or not declares_tasks(params.meta)):
            return await call_next(ctx)
        self._purge()
        job = Job(params.name, self.ttl_ms, self.poll_ms)

        async def run() -> Any:
            with search_guard(job.guard):
                return await call_next(ctx)

        runner = asyncio.create_task(run())
        job.runner = runner
        try:
            done, _ = await asyncio.wait({runner}, timeout=self.task_after)
            if not done and self.running() >= self.max_running:
                done, _ = await asyncio.wait({runner})          # too many tasks: answer directly
        except asyncio.CancelledError:
            job.stop("the request was cancelled")
            raise
        if done:
            return runner.result()
        # Registered before the reply, so a tasks/get for this id resolves at once.
        self.jobs[job.id] = job
        runner.add_done_callback(lambda _t: self._finish(job, ctx.protocol_version))
        return {"resultType": "task", **{k: v for k, v in job.view().items() if k not in ("result", "error")}}

    # ------------------------------------------------------------ tasks/*
    def methods(self) -> list[MethodBinding]:
        versions = frozenset(MODERN_PROTOCOL_VERSIONS)
        return [MethodBinding("tasks/get", TaskIdParams, self._get, versions),
                MethodBinding("tasks/update", UpdateTaskParams, self._update, versions),
                MethodBinding("tasks/cancel", TaskIdParams, self._cancel, versions)]

    def _lookup(self, params: Any) -> Job:
        if not declares_tasks(params.meta):
            raise MCPError(MISSING_CLIENT_CAPABILITY, "this request did not declare the tasks extension",
                           {"requiredCapabilities": {"extensions": {TASKS_ID: {}}}})
        self._purge()
        job = self.jobs.get(params.task_id)
        if job is None:
            raise MCPError(INVALID_PARAMS, "Failed to retrieve task: Task not found")
        return job

    async def _get(self, ctx: Any, params: TaskIdParams) -> dict[str, Any]:
        return {"resultType": "complete", **self._lookup(params).view()}

    async def _update(self, ctx: Any, params: UpdateTaskParams) -> dict[str, Any]:
        # Abacist never asks for input during a task, so no key is ever outstanding and every
        # response is ignored, as the extension specifies for keys that are not outstanding.
        self._lookup(params)
        return {"resultType": "complete"}

    async def _cancel(self, ctx: Any, params: TaskIdParams) -> dict[str, Any]:
        job = self._lookup(params)
        if job.status not in TERMINAL:
            job.stop("cancelled")
        return {"resultType": "complete"}
