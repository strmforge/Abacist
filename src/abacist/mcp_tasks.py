"""Background searches for the MCP server: plain-tool jobs for every client, and the MCP Tasks
extension ("io.modelcontextprotocol/tasks", protocol 2026-07-28) for clients that support it.

Both run on one registry (`Jobs`) and the same machinery:

- The search runs on a worker thread under `core.search_guard`. Every search loop passes a
  checkpoint, which counts the work for the status message and stops the search with
  `SearchCancelled` once the job is cancelled, its time to live has run out, or the server
  is shutting down.
- Plain jobs (any MCP client): a search tool still running after `wait_seconds` returns
  `{"job": <id>, "status": "working", ...}` instead of its answer. The client polls the
  ordinary tools `job_status` and `job_cancel`.
- Tasks (clients that declared the extension on the call): a search still running after
  `task_after` seconds becomes a task; the client polls `tasks/get` and may `tasks/cancel`.
  The tool's `wait_seconds` does not apply then.

Jobs and tasks live in memory, in this server process, for an hour from creation. They are
lost when the server stops, which for a stdio server is when the client disconnects. Ids are
random (192 bits) and act as bearer tokens; nothing lists them.
"""
from __future__ import annotations

import asyncio
import contextvars
import secrets
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import anyio.to_thread
import mcp_types
from mcp.server.extension import Extension, MethodBinding
from mcp.shared.exceptions import MCPError
from mcp_types import methods as _methods
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel

from .core import SearchCancelled, search_guard
from .service import UsageError

TASKS_ID = "io.modelcontextprotocol/tasks"
CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
MISSING_CLIENT_CAPABILITY = -32021
TERMINAL = frozenset({"completed", "failed", "cancelled"})
KEEP_AFTER_END_S = 60.0

# Set while a call runs as an MCP task: the tool then runs inline and never hands off a job.
_IN_TASK: contextvars.ContextVar[bool] = contextvars.ContextVar("abacist_in_task", default=False)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def declares_tasks(meta: Any) -> bool:
    """Did this request's `_meta` declare the tasks extension among the client capabilities?"""
    caps = meta.get(CLIENT_CAPABILITIES) if isinstance(meta, dict) else None
    extensions = caps.get("extensions") if isinstance(caps, dict) else None
    return isinstance(extensions, dict) and TASKS_ID in extensions


def _error(code: int, message: str, data: Any = None) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        out["data"] = data
    return out


class Job:
    """One search running in the background: a plain job ("job") or an MCP task ("task")."""

    def __init__(self, tool: str, kind: str, ttl_ms: int, poll_ms: int):
        self.id = secrets.token_urlsafe(24)
        self.tool = tool
        self.kind = kind
        self.ttl_ms = ttl_ms
        self.poll_ms = poll_ms
        self.created = time.monotonic()
        self.created_at = self.updated_at = _now_iso()
        self.status = "working"
        self.message = f"{tool}: started"
        self.work = 0
        self.result: Any = None
        self.error: dict[str, Any] | None = None
        self.stop_reason: str | None = None
        self.settled: float | None = None
        self.queued = True            # until a search slot is free
        self.runner: asyncio.Task[Any] | None = None
        self._stop = threading.Event()

    # -- called from the search thread
    def guard(self, n: int) -> None:
        self.work += n
        if self._stop.is_set():
            raise SearchCancelled(self.stop_reason or "stopped")
        if self.expired():
            self.stop("expired")
            raise SearchCancelled("expired")

    # -- called from the event loop
    def stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
        self._stop.set()

    def expired(self) -> bool:
        return time.monotonic() - self.created > self.ttl_ms / 1000

    def purgeable(self) -> bool:
        # Kept for a minute after it ends even past its time to live, so that a client polling
        # an expired job still sees why it failed.
        return (self.settled is not None and self.expired()
                and time.monotonic() - self.settled > KEEP_AFTER_END_S)

    def settle(self, status: str, *, result: Any = None, error: dict[str, Any] | None = None,
               message: str | None = None) -> None:
        if self.status in TERMINAL:
            return
        self.status, self.result, self.error = status, result, error
        self.message = message or self.message
        self.updated_at = _now_iso()
        self.settled = time.monotonic()

    def _message(self, position: int | None = None) -> str:
        if self.status == "working" and self.queued:
            where = f" (position {position})" if position else ""
            return f"{self.tool}: queued{where}, waiting for a free search slot"
        if self.status == "working":
            doing = "stopping" if self.stop_reason else "searching"
            return f"{self.tool}: {doing}, {self.work:,} search steps so far"
        return self.message

    def view_task(self, position: int | None = None) -> dict[str, Any]:
        """The task as `tasks/get` reports it (a DetailedTask). A queued task is 'working'."""
        out: dict[str, Any] = {"taskId": self.id, "status": self.status, "statusMessage": self._message(position),
                               "createdAt": self.created_at, "lastUpdatedAt": self.updated_at,
                               "ttlMs": self.ttl_ms, "pollIntervalMs": self.poll_ms}
        if self.status == "completed":
            out["result"] = self.result
        elif self.status == "failed":
            out["error"] = self.error
        return out

    def view_job(self, position: int | None = None) -> dict[str, Any]:
        """The job as the `job_status` tool reports it: queued, working, completed, failed or cancelled."""
        status = "queued" if self.status == "working" and self.queued else self.status
        out: dict[str, Any] = {"job": self.id, "tool": self.tool, "status": status,
                               "message": self._message(position), "searchSteps": self.work,
                               "startedAt": self.created_at, "updatedAt": self.updated_at}
        if status == "queued" and position:
            out["queuePosition"] = position
        if self.status == "working":
            out["pollAfterSeconds"] = max(1, round(self.poll_ms / 1000))
        elif self.status == "completed":
            out["result"] = self.result
        elif self.status == "failed":
            out["error"] = (self.error or {}).get("message", "failed")
        return out


def _stopped(job: Job) -> bool:
    """Settle a job whose search was stopped or whose runner ended abnormally. True if settled."""
    runner = job.runner
    assert runner is not None
    if not runner.cancelled():
        runner.exception()            # mark it retrieved: a stopped search ends with SearchCancelled
    if runner.cancelled():
        job.settle("failed", error=_error(INTERNAL_ERROR, "the server stopped before the search finished"),
                   message=f"{job.tool}: stopped with the server")
    elif job.stop_reason == "cancelled":
        job.settle("cancelled", message=f"{job.tool}: cancelled after {job.work:,} search steps")
    elif job.stop_reason is not None:
        job.settle("failed", error=_error(INTERNAL_ERROR, f"the search was stopped: {job.stop_reason}"),
                   message=f"{job.tool}: stopped ({job.stop_reason}) after {job.work:,} search steps")
    else:
        return False
    return True


class Busy(UsageError):
    """Every search slot is taken and the queue is full."""


class Jobs:
    """Registry of searches, shared by direct answers, plain jobs and MCP tasks.

    `ttl_ms` is how long a job lives from creation and `poll_ms` the suggested polling
    interval. At most `max_running` searches compute at once (they share one Python process,
    so more would only slow each other down); up to `max_waiting` more wait in line, first
    come first served, and show as queued. Beyond that a new search is refused as busy
    rather than kept waiting.

    All bookkeeping happens on the event loop thread, so it needs no lock; it uses no asyncio
    primitives, so one registry can serve successive event loops.
    """

    def __init__(self, *, ttl_ms: int = 3_600_000, poll_ms: int = 1_000, max_running: int = 4,
                 max_waiting: int = 32):
        self.ttl_ms = ttl_ms
        self.poll_ms = poll_ms
        self.max_running = max_running
        self.max_waiting = max_waiting
        self.jobs: dict[str, Job] = {}
        self.in_use = 0
        self.waiting: list[Job] = []

    def new(self, tool: str, kind: str) -> Job:
        self.purge()
        return Job(tool, kind, self.ttl_ms, self.poll_ms)

    def full(self) -> bool:
        return self.in_use + len(self.waiting) >= self.max_running + self.max_waiting

    def position(self, job: Job) -> int | None:
        return self.waiting.index(job) + 1 if job in self.waiting else None

    async def _take_slot(self, job: Job) -> None:
        """Wait in line for a search slot; a cancelled or expired job leaves the line."""
        self.waiting.append(job)
        try:
            while True:
                if job._stop.is_set():            # checked before taking a slot, never after
                    raise SearchCancelled(job.stop_reason or "stopped")
                if job.expired():
                    job.stop("expired")
                    raise SearchCancelled("expired")
                if self.waiting[0] is job and self.in_use < self.max_running:
                    break
                await asyncio.sleep(0.05)
        finally:
            self.waiting.remove(job)
        self.in_use += 1
        job.queued = False

    def purge(self) -> None:
        for jid, job in list(self.jobs.items()):
            if job.purgeable():
                del self.jobs[jid]
            elif job.expired() and job.status not in TERMINAL:
                job.stop("expired")

    def get(self, job_id: str, kind: str) -> Job | None:
        self.purge()
        job = self.jobs.get(job_id)
        return job if job is not None and job.kind == kind else None

    def stop_all(self, reason: str = "the server is shutting down") -> None:
        for job in self.jobs.values():
            if job.status not in TERMINAL:
                job.stop(reason)

    async def start(self, job: Job, work: Callable[[], Any], wait: float | None) -> bool:
        """Run `work` (a coroutine factory) for `job`; wait up to `wait` seconds (None: until done).

        Returns True if it finished within the wait; otherwise the job is registered (so a
        status request for its id resolves at once) and keeps running, or waiting for a slot,
        in the background. Raises `Busy` if every slot is taken and the queue is full.
        """
        if self.full():
            raise Busy(f"busy: {self.in_use} searches are running and {len(self.waiting)} are waiting, the most "
                       "this server takes; try again in a little while, or stop a search you no longer need "
                       "with job_cancel")

        async def run() -> Any:
            await self._take_slot(job)
            try:
                with search_guard(job.guard):
                    return await work()
            finally:
                self.in_use -= 1

        runner = asyncio.create_task(run())
        job.runner = runner
        try:
            done, _ = await asyncio.wait({runner}, timeout=wait)
        except asyncio.CancelledError:
            job.stop("the request was cancelled")
            raise
        if done:
            return True
        self.jobs[job.id] = job
        return False

    async def run_plain(self, tool: str, compute: Callable[[], dict[str, Any]], wait_seconds: float) -> dict[str, Any]:
        """Run a search tool's computation, handing it off as a plain job after `wait_seconds`."""
        if _IN_TASK.get():                                      # an MCP task already runs this call
            return await anyio.to_thread.run_sync(compute)
        job = self.new(tool, "job")
        if await self.start(job, lambda: anyio.to_thread.run_sync(compute), max(wait_seconds, 0.05)):
            return job.runner.result()                          # type: ignore[union-attr]
        job.runner.add_done_callback(lambda _t: self._settle_plain(job))  # type: ignore[union-attr]
        status = "queued" if job.queued else "working"
        doing = "is waiting for a free search slot" if job.queued else f"is still searching after {wait_seconds:g} s"
        return {
            "job": job.id, "tool": tool, "status": status,
            "message": f"{tool} {doing} and continues in the background",
            "next": ("call job_status with this job id every few seconds until its status is completed, "
                     "failed or cancelled; call job_cancel to stop the search"),
        }

    def _settle_plain(self, job: Job) -> None:
        if _stopped(job):
            return
        exc = job.runner.exception()                            # type: ignore[union-attr]
        if isinstance(exc, (UsageError, SearchCancelled)):
            job.settle("failed", error=_error(INVALID_PARAMS, str(exc)), message=f"{job.tool}: failed")
        elif exc is not None:
            job.settle("failed", error=_error(INTERNAL_ERROR, "internal error"), message=f"{job.tool}: failed")
        else:
            job.settle("completed", result=job.runner.result(),  # type: ignore[union-attr]
                       message=f"{job.tool}: finished after {job.work:,} search steps")


class TaskIdParams(mcp_types.RequestParams):
    task_id: str


class UpdateTaskParams(mcp_types.RequestParams):
    task_id: str
    input_responses: dict[str, Any]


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
    """Hands slow search calls back as MCP tasks and serves tasks/get, tasks/update, tasks/cancel.

    `task_after` is how long (seconds) a call may run before it becomes a task.
    """

    identifier = TASKS_ID

    def __init__(self, jobs: Jobs, tools: set[str], *, task_after: float = 2.0):
        self.registry = jobs
        self.tool_names = set(tools)
        self.task_after = task_after

    def _finish(self, job: Job, version: str) -> None:
        if _stopped(job):
            return
        exc = job.runner.exception()                            # type: ignore[union-attr]
        if isinstance(exc, MCPError):
            job.settle("failed", error=_error(exc.code, exc.message, exc.data), message=f"{job.tool}: failed")
        elif exc is not None:
            job.settle("failed", error=_error(INTERNAL_ERROR, "internal error"), message=f"{job.tool}: failed")
        else:
            try:
                result = _wire_result(job.runner.result(), version)  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001 - reported to the client as a failed task
                job.settle("failed", error=_error(INTERNAL_ERROR, "the tool returned a result that could not be delivered"),
                           message=f"{job.tool}: failed")
                return
            job.settle("completed", result=result, message=f"{job.tool}: finished after {job.work:,} search steps")

    # ------------------------------------------------------------ tools/call
    async def intercept_tool_call(self, params: Any, ctx: Any, call_next: Any) -> Any:
        if (params.name not in self.tool_names or ctx.protocol_version not in MODERN_PROTOCOL_VERSIONS
                or not declares_tasks(params.meta) or self.registry.full()):
            # A full queue is refused by the tool itself, as an ordinary "busy" tool error.
            return await call_next(ctx)
        job = self.registry.new(params.name, "task")

        async def work() -> Any:
            _IN_TASK.set(True)
            return await call_next(ctx)

        if await self.registry.start(job, work, self.task_after):
            return job.runner.result()                          # type: ignore[union-attr]
        job.runner.add_done_callback(lambda _t: self._finish(job, ctx.protocol_version))  # type: ignore[union-attr]
        return {"resultType": "task", **{k: v for k, v in job.view_task().items() if k not in ("result", "error")}}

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
        job = self.registry.get(params.task_id, "task")
        if job is None:
            raise MCPError(INVALID_PARAMS, "Failed to retrieve task: Task not found")
        return job

    async def _get(self, ctx: Any, params: TaskIdParams) -> dict[str, Any]:
        job = self._lookup(params)
        return {"resultType": "complete", **job.view_task(self.registry.position(job))}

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
