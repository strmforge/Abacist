"""MCP Tasks extension, driven in-process through the official SDK client (skipped without `mcp`).

The test client below is a minimal tasks client: it declares the extension, claims the
`resultType: "task"` result of `tools/call`, and polls `tasks/get` until the task ends.
"""
from __future__ import annotations

import asyncio
import json
import tempfile
import time
import unittest
from typing import Any, Literal

try:
    import mcp_types
    from mcp import Client
    from mcp.client.extension import ClaimContext, ClientExtension, ResultClaim
    from mcp.shared.exceptions import MCPError
    from pydantic import TypeAdapter
except ImportError:  # pragma: no cover - optional dependency
    Client = None

if Client is not None:
    from abacist.mcp_server import create_server
    from abacist.mcp_tasks import TASKS_ID
    from abacist.store import Store

    class CreatedTask(mcp_types.Result):
        result_type: Literal["task"]
        task_id: str
        status: str
        ttl_ms: int | None = None
        poll_interval_ms: int | None = None

    class TaskIdArgs(mcp_types.RequestParams):
        task_id: str

    class UpdateArgs(mcp_types.RequestParams):
        task_id: str
        input_responses: dict[str, Any]

    class TaskRequest(mcp_types.Request):
        method: str
        params: TaskIdArgs | UpdateArgs

    async def task_call(session: Any, method: str, task_id: str, **extra: Any) -> dict[str, Any]:
        args = UpdateArgs(task_id=task_id, **extra) if extra else TaskIdArgs(task_id=task_id)
        return await session.send_request(TaskRequest(method=method, params=args), TypeAdapter(dict[str, Any]))

    class PollingTasks(ClientExtension):
        identifier = TASKS_ID

        def __init__(self) -> None:
            self.seen: list[str] = []

        def claims(self) -> list[ResultClaim[Any]]:
            return [ResultClaim(result_type="task", model=CreatedTask, resolve=self._resolve)]

        async def _resolve(self, created: CreatedTask, ctx: ClaimContext) -> mcp_types.CallToolResult:
            self.seen.append(created.status)
            while True:
                got = await task_call(ctx.session, "tasks/get", created.task_id)
                self.seen.append(got["status"])
                if got["status"] == "completed":
                    return mcp_types.CallToolResult.model_validate(got["result"])
                if got["status"] in ("failed", "cancelled"):
                    raise RuntimeError(json.dumps(got))
                await asyncio.sleep(0.05)


def grid(k: int = 12, axes: str = "xyz") -> list[dict[str, Any]]:
    """Counters that can move up and down: a search that takes as long as its budget."""
    e: list[dict[str, Any]] = []
    for v in axes:
        e.append({"kind": "claim", "id": f"c{v}", "ref": f"var.{v}", "value": 0, "evidence": "observed", "source": "start"})
        e.append({"kind": "action", "id": f"{v}_up", "pre": [[f"var.{v}", "lt", k]],
                  "effects": [[f"var.{v}", "add", 1]], "repeatable": True})
        e.append({"kind": "action", "id": f"{v}_down", "pre": [[f"var.{v}", "gt", 0]],
                  "effects": [[f"var.{v}", "add", -1]], "repeatable": True})
    e.append({"kind": "goal", "id": "never", "when": [["var.x", "eq", -1]]})
    return e


def payload(result: Any) -> dict[str, Any]:
    sc = result.structured_content
    if sc is not None:
        return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
    return json.loads(result.content[0].text)


SHORT = {"goal": "never", "max_depth": 50, "max_states": 3_000}         # well under a second
LONG = {"goal": "never", "max_depth": 50, "max_states": 2_000_000}      # minutes


def run(coro: Any) -> Any:
    return asyncio.run(coro)


@unittest.skipIf(Client is None, "mcp SDK not installed")
class TestTasks(unittest.TestCase):
    def setUp(self) -> None:
        self.root = tempfile.mkdtemp()

    def world(self, server: Any) -> str:
        async def go() -> str:
            async with Client(server) as c:
                h = payload(await c.call_tool("world_new", {"title": "grid"}))["world"]
                return payload(await c.call_tool("world_record", {"world": h, "entries": grid()}))["world"]
        return run(go())

    def test_a_slow_search_becomes_a_task_and_gives_the_same_answer(self) -> None:
        server = create_server(Store(self.root), task_after=0.05)
        h = self.world(server)
        ext = PollingTasks()

        async def go() -> tuple[dict[str, Any], dict[str, Any]]:
            async with Client(server) as plain:
                direct = payload(await plain.call_tool("ask_reachable", {"world": h, **SHORT}))
            async with Client(server, extensions=[ext]) as c:
                via_task = payload(await c.call_tool("ask_reachable", {"world": h, **SHORT}))
            return direct, via_task
        direct, via_task = run(go())
        self.assertEqual(ext.seen[0], "working")
        self.assertEqual(ext.seen[-1], "completed")
        direct["search"].pop("statesExpanded", None)
        via_task["search"].pop("statesExpanded", None)
        self.assertEqual(direct, via_task)
        self.assertEqual(direct["answer"], "undetermined")

    def test_a_quick_search_is_answered_directly(self) -> None:
        server = create_server(Store(self.root), task_after=30)
        h = self.world(server)
        ext = PollingTasks()

        async def go() -> dict[str, Any]:
            async with Client(server, extensions=[ext]) as c:
                return payload(await c.call_tool("ask_reachable", {"world": h, **SHORT}))
        self.assertEqual(run(go())["answer"], "undetermined")
        self.assertEqual(ext.seen, [])

    def test_a_client_without_the_extension_never_gets_a_task(self) -> None:
        server = create_server(Store(self.root), task_after=0.01)
        h = self.world(server)

        async def go() -> dict[str, Any]:
            async with Client(server) as c:
                return payload(await c.call_tool("simulate", {"world": h, "horizon": 4}))
        self.assertTrue(run(go())["complete"])

    def test_cancel_stops_the_search_and_the_server_stays_responsive(self) -> None:
        server = create_server(Store(self.root), task_after=0.05)
        h = self.world(server)

        async def go() -> dict[str, Any]:
            async with Client(server, extensions=[PollingTasks()]) as c:
                created = await c.session.call_tool("ask_reachable", {"world": h, **LONG}, allow_claimed=True)
                self.assertIsInstance(created, CreatedTask)
                tid = created.task_id
                self.assertGreaterEqual(len(tid), 32)
                await asyncio.sleep(0.3)
                t0 = time.monotonic()
                await c.call_tool("world_list", {})
                quick = time.monotonic() - t0
                running = await task_call(c.session, "tasks/get", tid)
                ack = await task_call(c.session, "tasks/cancel", tid)
                self.assertEqual(ack["resultType"], "complete")
                deadline = time.monotonic() + 10
                while True:
                    got = await task_call(c.session, "tasks/get", tid)
                    if got["status"] != "working" or time.monotonic() > deadline:
                        break
                    await asyncio.sleep(0.05)
                return {"quick": quick, "running": running, "final": got}
        out = run(go())
        self.assertLess(out["quick"], 1.0)
        self.assertEqual(out["running"]["status"], "working")
        self.assertIn("search steps so far", out["running"]["statusMessage"])
        self.assertEqual(out["running"]["pollIntervalMs"], 1000)
        self.assertEqual(out["final"]["status"], "cancelled")
        self.assertNotIn("result", out["final"])

    def test_cancelling_a_simulate_task_stops_it_promptly(self) -> None:
        server = create_server(Store(self.root), task_after=0.05)
        h = self.world(server)
        goals = [{"id": f"g{i}", "when": [["var.x", "eq", i % 13]]} for i in range(20)]

        async def go() -> tuple[dict[str, Any], float]:
            async with Client(server, extensions=[PollingTasks()]) as c:
                created = await c.session.call_tool("simulate", {"world": h, "horizon": 30, "goals": goals},
                                                    allow_claimed=True)
                await asyncio.sleep(0.3)
                await task_call(c.session, "tasks/cancel", created.task_id)
                asked = time.monotonic()
                while (got := await task_call(c.session, "tasks/get", created.task_id))["status"] == "working":
                    if time.monotonic() - asked > 10:
                        break
                    await asyncio.sleep(0.02)
                return got, time.monotonic() - asked
        got, waited = run(go())
        self.assertEqual(got["status"], "cancelled")
        self.assertLess(waited, 2.0)

    # ---------------------------------------------------------- plain-tool jobs (any client)
    def test_a_plain_job_reports_the_same_answer_through_job_status(self) -> None:
        server = create_server(Store(self.root))
        h = self.world(server)

        async def go() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], list[str]]:
            async with Client(server) as c:
                direct = payload(await c.call_tool("ask_reachable", {"world": h, **SHORT}))
                handed = payload(await c.call_tool("ask_reachable", {"world": h, **SHORT, "wait_seconds": 0}))
                seen = []
                while True:
                    st = payload(await c.call_tool("job_status", {"job": handed["job"]}))
                    seen.append(st["status"])
                    if st["status"] != "working":
                        return direct, handed, st, seen
                    await asyncio.sleep(0.05)
        direct, handed, final, seen = run(go())
        self.assertEqual(handed["status"], "working")
        self.assertIn("job_status", handed["next"])
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["result"], direct)

    def test_cancelling_a_plain_job_stops_the_search(self) -> None:
        server = create_server(Store(self.root))
        h = self.world(server)

        async def go() -> dict[str, Any]:
            async with Client(server) as c:
                handed = payload(await c.call_tool("ask_reachable", {"world": h, **LONG, "wait_seconds": 0}))
                jid = handed["job"]
                await asyncio.sleep(0.3)
                running = payload(await c.call_tool("job_status", {"job": jid}))
                await c.call_tool("job_cancel", {"job": jid})
                while (st := payload(await c.call_tool("job_status", {"job": jid})))["status"] == "working":
                    await asyncio.sleep(0.02)
                await asyncio.sleep(0.3)
                later = payload(await c.call_tool("job_status", {"job": jid}))
                return {"running": running, "stopped": st, "later": later}
        out = run(go())
        self.assertEqual(out["running"]["status"], "working")
        self.assertGreater(out["running"]["searchSteps"], 0)
        self.assertEqual(out["stopped"]["status"], "cancelled")
        self.assertEqual(out["later"]["searchSteps"], out["stopped"]["searchSteps"])   # no more work done
        self.assertNotIn("result", out["stopped"])

    def test_concurrent_search_cancels_and_releases_its_job_slot(self) -> None:
        entries = grid(40, "xyzuv")
        for entry in entries:
            if entry["kind"] == "action":
                entry["actor"] = entry["id"].split("_", 1)[0]
        server = create_server(Store(self.root), max_running=1)

        async def go():
            async with Client(server) as c:
                h0 = payload(await c.call_tool("world_new", {"title": "parallel counters"}))["world"]
                h = payload(await c.call_tool("world_record", {"world": h0, "entries": entries}))["world"]
                args = {"world": h, "goal": "never"}
                handed = payload(await c.call_tool("ask_concurrent", {**args, "max_ticks": 50,
                                                                      "max_states": 2_000_000, "wait_seconds": 0}))
                self.assertEqual(handed["tool"], "ask_concurrent")
                job = {"job": handed["job"]}
                working = payload(await c.call_tool("job_status", job))
                self.assertEqual(working["status"], "working")
                self.assertGreater(working["searchSteps"], 0)
                await c.call_tool("job_cancel", job)
                while (stopped := payload(await c.call_tool("job_status", job)))["status"] == "working":
                    await asyncio.sleep(0.02)
                self.assertEqual(stopped["status"], "cancelled")
                self.assertNotIn("result", stopped)
                after = payload(await c.call_tool("ask_concurrent", {**args, "max_ticks": 0}))
                self.assertEqual(after["answer"], "not_within_depth")
                later = payload(await c.call_tool("job_status", job))
                self.assertEqual(later["searchSteps"], stopped["searchSteps"])

        run(asyncio.wait_for(go(), timeout=10))

    def test_a_full_server_queues_then_refuses_instead_of_blocking(self) -> None:
        # Several agents share one server: searches beyond the running limit wait in line and
        # say so at once; beyond the queue they are refused as busy. No call blocks.
        server = create_server(Store(self.root), max_running=2, max_waiting=2)
        h = self.world(server)

        async def go() -> dict[str, Any]:
            out: dict[str, Any] = {"handed": [], "seconds": []}
            async with Client(server) as c:
                for _ in range(4):
                    t0 = time.monotonic()
                    out["handed"].append(payload(await c.call_tool("ask_reachable",
                                                                   {"world": h, **LONG, "wait_seconds": 0})))
                    out["seconds"].append(time.monotonic() - t0)
                t0 = time.monotonic()
                out["busy"] = await c.call_tool("ask_reachable", {"world": h, **SHORT, "wait_seconds": 0})
                out["seconds"].append(time.monotonic() - t0)
                ids = [j["job"] for j in out["handed"]]
                out["queued"] = payload(await c.call_tool("job_status", {"job": ids[3]}))
                await c.call_tool("job_cancel", {"job": ids[2]})          # leaves the line without running
                await c.call_tool("job_cancel", {"job": ids[0]})          # frees a slot for the last one
                deadline = time.monotonic() + 10
                while True:
                    states = [payload(await c.call_tool("job_status", {"job": j})) for j in ids]
                    if (states[0]["status"] == "cancelled" and states[2]["status"] == "cancelled"
                            and states[3]["status"] == "working") or time.monotonic() > deadline:
                        break
                    await asyncio.sleep(0.05)
                out["states"] = states
                for j in ids:
                    await c.call_tool("job_cancel", {"job": j})
            return out
        out = run(go())
        self.assertEqual([j["status"] for j in out["handed"]], ["working", "working", "queued", "queued"])
        self.assertTrue(all(s < 1.0 for s in out["seconds"]), out["seconds"])
        self.assertTrue(out["busy"].is_error)
        self.assertIn("busy", out["busy"].content[0].text)
        self.assertEqual((out["queued"]["status"], out["queued"]["queuePosition"]), ("queued", 2))
        states = out["states"]
        self.assertEqual([s["status"] for s in states], ["cancelled", "working", "cancelled", "working"])
        self.assertEqual(states[2]["searchSteps"], 0)                 # the queued job never ran

    def test_plain_job_tools_reject_bad_input(self) -> None:
        server = create_server(Store(self.root))
        h = self.world(server)

        async def go() -> list[Any]:
            async with Client(server) as c:
                return [await c.call_tool("job_status", {"job": "nope"}),
                        await c.call_tool("job_cancel", {"job": "nope"}),
                        await c.call_tool("ask_reachable", {"world": h, **SHORT, "wait_seconds": -1})]
        for res in run(go()):
            self.assertTrue(res.is_error)

    def test_a_tasks_client_gets_a_task_not_a_plain_job(self) -> None:
        server = create_server(Store(self.root), task_after=30)
        h = self.world(server)

        async def go() -> dict[str, Any]:
            async with Client(server, extensions=[PollingTasks()]) as c:
                return payload(await c.call_tool("ask_reachable", {"world": h, **SHORT, "wait_seconds": 0}))
        out = run(go())
        self.assertNotIn("job", out)
        self.assertEqual(out["answer"], "undetermined")

    def test_a_task_past_its_time_to_live_fails(self) -> None:
        server = create_server(Store(self.root), task_after=0.05, task_ttl_ms=400)
        h = self.world(server)

        async def go() -> dict[str, Any]:
            async with Client(server, extensions=[PollingTasks()]) as c:
                created = await c.session.call_tool("ask_reachable", {"world": h, **LONG}, allow_claimed=True)
                deadline = time.monotonic() + 10
                while True:
                    got = await task_call(c.session, "tasks/get", created.task_id)
                    if got["status"] != "working" or time.monotonic() > deadline:
                        return got
                    await asyncio.sleep(0.05)
        got = run(go())
        self.assertEqual(got["status"], "failed")
        self.assertIn("expired", got["error"]["message"])

    def test_task_methods_check_the_capability_and_the_id(self) -> None:
        server = create_server(Store(self.root), task_after=0.05)
        h = self.world(server)

        async def go() -> dict[str, Any]:
            out: dict[str, Any] = {}
            async with Client(server) as plain:
                try:
                    await task_call(plain.session, "tasks/get", "nope")
                except MCPError as exc:
                    out["undeclared"] = (exc.code, exc.data)
            async with Client(server, extensions=[PollingTasks()]) as c:
                try:
                    await task_call(c.session, "tasks/get", "nope")
                except MCPError as exc:
                    out["unknown"] = exc.code
                created = await c.session.call_tool("ask_reachable", {"world": h, **SHORT}, allow_claimed=True)
                tid = created.task_id
                out["update"] = await task_call(c.session, "tasks/update", tid, input_responses={"x": {"action": "accept"}})
                while (got := await task_call(c.session, "tasks/get", tid))["status"] == "working":
                    await asyncio.sleep(0.05)
                await task_call(c.session, "tasks/cancel", tid)          # after the end: acknowledged, no change
                out["after_cancel"] = await task_call(c.session, "tasks/get", tid)
                out["done"] = got
            return out
        out = run(go())
        self.assertEqual(out["undeclared"][0], -32021)
        self.assertIn(TASKS_ID, out["undeclared"][1]["requiredCapabilities"]["extensions"])
        self.assertEqual(out["unknown"], -32602)
        self.assertEqual(out["update"]["resultType"], "complete")
        self.assertEqual(out["done"]["status"], "completed")
        self.assertEqual(out["after_cancel"]["status"], "completed")
        self.assertEqual(out["done"]["result"]["resultType"], "complete")
        self.assertFalse(out["done"]["result"].get("isError", False))

    def test_shutting_down_does_not_wait_for_a_running_search(self) -> None:
        server = create_server(Store(self.root), task_after=0.05)
        h = self.world(server)

        async def go() -> float:
            async with Client(server, extensions=[PollingTasks()]) as c:
                await c.session.call_tool("ask_reachable", {"world": h, **LONG}, allow_claimed=True)
                await asyncio.sleep(0.2)
                t0 = time.monotonic()
            return time.monotonic() - t0
        self.assertLess(run(go()), 5.0)


if __name__ == "__main__":
    unittest.main()
