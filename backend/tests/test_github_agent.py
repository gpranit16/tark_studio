"""Phase 3 tests for unified 3-way intent routing, GitHub MCP agent loop, Redis cache, and HITL resume."""

import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import AsyncClient
from langgraph.checkpoint.memory import MemorySaver

from app.ai.graph import close_checkpointer, set_test_checkpointer, stream_chat_workflow
from app.ai.intent import IntentDecision, classify_web_intent
from app.config import settings
from app.mcp.runner import run_github_mcp_loop
from app.rag.cache import redis_cache


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def setex(self, key: str, ttl: int, value: bytes):
        self.store[key] = value
        return True


def _parse_sse(raw_chunks: list[str]) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    buf = "".join(raw_chunks)
    while "\n\n" in buf:
        block, buf = buf.split("\n\n", 1)
        ev, data = "", {}
        for line in block.strip().split("\n"):
            if line.startswith("event: "):
                ev = line.split("event: ", 1)[1].strip()
            elif line.startswith("data: "):
                data = json.loads(line.split("data: ", 1)[1].strip())
        if ev:
            events.append((ev, data))
    return events


@pytest.mark.asyncio
async def test_unified_intent_router_3way_and_capability_guards(monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "gsk_dummy")

    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({
                    "route": "github_mcp",
                    "needs_web_search": False,
                    "repo_hint": "https://github.com/gpranit16/tark_studio",
                    "github_intent": "read",
                    "reason": "Inspect repository commits",
                })
            )
        )
    ]
    fake_client = MagicMock()
    fake_client.chat.completions.create = AsyncMock(return_value=fake_resp)

    with patch("app.ai.intent._get_pooled_intent_client", return_value=fake_client):
        # Connected user -> routes cleanly to github_mcp with normalized owner/repo
        dec_connected = await classify_web_intent(
            "Check recent commits in tark_studio",
            github_connected=True,
            github_login="gpranit16",
        )
        assert dec_connected.route == "github_mcp"
        assert dec_connected.needs_github_mcp is True
        assert dec_connected.needs_web_search is False
        assert dec_connected.repo_hint == "gpranit16/tark_studio"

        # Disconnected user -> safety boundary blocks github_mcp route even if model emitted it
        dec_disconnected = await classify_web_intent(
            "Check recent commits in tark_studio",
            github_connected=False,
        )
        assert dec_disconnected.route == "direct"
        assert dec_disconnected.needs_github_mcp is False


@pytest.mark.asyncio
async def test_github_mcp_runner_parallel_reads_and_redis_cache(monkeypatch):
    fake_redis = _FakeRedis()
    monkeypatch.setattr(redis_cache, "get_client", AsyncMock(return_value=fake_redis))

    plan_turn = 0

    async def fake_complete_with_tools(**kwargs):
        nonlocal plan_turn
        plan_turn += 1
        if plan_turn == 1:
            return {
                "content": "",
                "tool_calls": [
                    {"id": "c1", "name": "get_repo_tree", "arguments": {"owner": "alice", "repo": "demo"}},
                    {"id": "c2", "name": "list_repo_activity", "arguments": {"owner": "alice", "repo": "demo", "kind": "commits"}},
                ],
            }
        return {"content": "Gathered enough info.", "tool_calls": []}

    call_counts: dict[str, int] = {}

    async def fake_call_tool(tool_name: str, arguments: dict, github_pat: str, **kwargs):
        call_counts[tool_name] = call_counts.get(tool_name, 0) + 1
        if tool_name == "get_repo_tree":
            return {"repo": "alice/demo", "entries": [{"path": "README.md", "type": "file", "size": 120}]}
        return {
            "repo": "alice/demo",
            "kind": "commits",
            "items": [{"sha": "abc1234", "message": "Initial commit", "html_url": "https://github.com/alice/demo/commit/abc1234"}],
        }

    with patch("app.mcp.runner.complete_with_tools", side_effect=fake_complete_with_tools), \
         patch("app.mcp.runner.github_mcp_host.call_tool", side_effect=fake_call_tool):
        res1 = await run_github_mcp_loop(
            query="Inspect repo and latest commits",
            recent_turns=None,
            model="llama-3.3-70b-versatile",
            provider="groq",
            github_pat="pat-alice",
            github_login="alice",
            repo_hint="alice/demo",
        )
        assert call_counts == {"get_repo_tree": 1, "list_repo_activity": 1}
        assert len(res1["citations"]) == 1
        assert "abc1234" in res1["context_block"]

        # Second invocation with identical tool calls must hit Redis cache (0 extra MCP calls!)
        plan_turn = 0
        res2 = await run_github_mcp_loop(
            query="Inspect repo and latest commits",
            recent_turns=None,
            model="llama-3.3-70b-versatile",
            provider="groq",
            github_pat="pat-alice",
            github_login="alice",
            repo_hint="alice/demo",
        )
        assert call_counts == {"get_repo_tree": 1, "list_repo_activity": 1}
        assert all(step["cached"] is True for step in res2["tool_trace"])


@pytest.mark.asyncio
async def test_hitl_interrupt_and_resume_via_api(test_client: AsyncClient, monkeypatch):
    await close_checkpointer()
    set_test_checkpointer(MemorySaver())
    monkeypatch.setattr(settings, "github_mcp_enabled", True)
    monkeypatch.setattr(settings, "groq_api_key", "gsk_dummy")
    monkeypatch.setattr(redis_cache, "get_client", AsyncMock(return_value=None))

    created_issues: list[dict] = []

    async def fake_resolve_pat(token):
        if token == "sess-alice":
            return ("ghp_alice_secret", "alice")
        return None

    async def fake_get_status(token):
        if token == "sess-alice":
            return {"connected": True, "login": "alice"}
        return {"connected": False}

    async def fake_classify(query, **kwargs):
        return IntentDecision(route="github_mcp", needs_github_mcp=True, repo_hint="alice/tark", github_intent="write")

    async def fake_complete_with_tools(**kwargs):
        return {
            "content": "",
            "tool_calls": [
                {
                    "id": "w1",
                    "name": "create_issue",
                    "arguments": {"owner": "alice", "repo": "tark", "title": "Draft Title", "body": "Fix bug"},
                }
            ],
        }

    async def fake_call_tool(tool_name: str, arguments: dict, github_pat: str, **kwargs):
        assert github_pat == "ghp_alice_secret"
        created_issues.append(arguments)
        return {
            "number": 99,
            "title": arguments["title"],
            "state": "open",
            "html_url": "https://github.com/alice/tark/issues/99",
        }

    async def fake_stream(*args, **kwargs):
        yield "Issue created successfully."

    conv_id = str(uuid.uuid4())

    try:
        with patch("app.ai.graph.github_session_store.get_status", side_effect=fake_get_status), \
             patch("app.ai.graph.github_session_store.resolve_pat", side_effect=fake_resolve_pat), \
             patch("app.ai.graph.classify_web_intent", side_effect=fake_classify), \
             patch("app.mcp.runner.complete_with_tools", side_effect=fake_complete_with_tools), \
             patch("app.mcp.runner.github_mcp_host.call_tool", side_effect=fake_call_tool), \
             patch("app.ai.graph.get_model_stream", side_effect=fake_stream), \
             patch("app.api.chat._persist_user_turn", new=AsyncMock()), \
             patch("app.api.chat.async_session_factory", side_effect=RuntimeError("skip db")):

            # 1. Initial stream MUST pause for approval and emit tool_approval_required without calling create_issue
            chunks_1: list[str] = []
            async with test_client.stream(
                "POST",
                "/api/v1/chat/stream",
                headers={"X-GitHub-Session": "sess-alice"},
                json={
                    "conversation_id": conv_id,
                    "messages": [{"role": "user", "content": "Open an issue on alice/tark to fix bug"}],
                    "model": "llama-3.3-70b-versatile",
                },
            ) as resp1:
                assert resp1.status_code == 200
                async for txt in resp1.aiter_text():
                    chunks_1.append(txt)

            events_1 = _parse_sse(chunks_1)
            approval_events = [d for ev, d in events_1 if ev == "tool_approval_required"]
            assert len(approval_events) == 1
            assert approval_events[0]["tool"] == "create_issue"
            assert approval_events[0]["repo"] == "alice/tark"
            assert created_issues == []  # Zero mutations before human approval!

            # 2. Resume with approval + edited title -> executes create_issue ONCE and streams completion
            chunks_2: list[str] = []
            async with test_client.stream(
                "POST",
                "/api/v1/chat/resume",
                headers={"X-GitHub-Session": "sess-alice"},
                json={
                    "conversation_id": conv_id,
                    "approved": True,
                    "arguments": {"title": "Confirmed Bug Title"},
                    "model": "llama-3.3-70b-versatile",
                },
            ) as resp2:
                assert resp2.status_code == 200
                async for txt in resp2.aiter_text():
                    chunks_2.append(txt)

            events_2 = _parse_sse(chunks_2)
            assert len(created_issues) == 1
            assert created_issues[0]["title"] == "Confirmed Bug Title"
            assert any(ev == "sources" and d["rag_status"]["github_mcp"] is True for ev, d in events_2)
            tokens = "".join(d.get("delta", "") for ev, d in events_2 if ev == "token")
            assert "Issue created successfully." in tokens
            assert any(ev == "done" and d.get("status") == "completed" for ev, d in events_2)
    finally:
        set_test_checkpointer(None)
        await close_checkpointer()


@pytest.mark.asyncio
async def test_local_sovereign_and_pdf_modes_block_github_mcp(monkeypatch):
    await close_checkpointer()
    set_test_checkpointer(MemorySaver())
    monkeypatch.setattr(settings, "github_mcp_enabled", True)

    router_called = False

    async def fail_if_called(*args, **kwargs):
        nonlocal router_called
        router_called = True
        return IntentDecision(route="github_mcp", needs_github_mcp=True)

    async def fake_stream(*args, **kwargs):
        yield "Local reply"

    try:
        with patch("app.ai.graph.classify_web_intent", side_effect=fail_if_called), \
             patch("app.ai.graph.get_model_stream", side_effect=fake_stream):
            chunks = [
                c
                async for c in stream_chat_workflow(
                    messages=[{"role": "user", "content": "Check my GitHub repo"}],
                    model="llama3.2",
                    web_search_mode="auto",
                    github_session_token="sess-alice",
                )
            ]
            assert router_called is False
            assert any("event: done" in c for c in chunks)
    finally:
        set_test_checkpointer(None)
        await close_checkpointer()
