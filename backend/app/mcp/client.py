"""TARK Studio — Protocol-Compliant MCP Host Client for GitHub Tools."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from mcp.client.session import ClientSession
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import Tool as MCPTool

from app.mcp.github_server import _github_pat_ctx, _github_request, github_mcp

logger = logging.getLogger(__name__)

# Write/mutating tools separated explicitly for LangGraph HITL approval gating.
WRITE_TOOLS = frozenset({"create_issue"})
_TOOL_TIMEOUT_SEC = 8.0


def _mcp_tool_to_openai_schema(tool: MCPTool) -> Dict[str, Any]:
    """Convert an MCP JSON-Schema tool definition into Groq/OpenAI function-calling schema."""
    schema = dict(tool.inputSchema or {"type": "object", "properties": {}})
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": (tool.description or "").strip(),
            "parameters": schema,
        },
    }


def _extract_call_result(result: Any) -> Dict[str, Any]:
    """Normalize an MCP CallToolResult payload into a clean dictionary."""
    if getattr(result, "isError", False):
        text_parts = [
            getattr(block, "text", str(block))
            for block in (getattr(result, "content", None) or [])
        ]
        err_msg = " ".join(p for p in text_parts if p).strip() or "MCP tool execution failed."
        raise RuntimeError(err_msg)

    payload: Any = getattr(result, "structuredContent", None)
    if not isinstance(payload, dict):
        content_blocks = getattr(result, "content", None) or []
        texts = [getattr(block, "text", "") for block in content_blocks if getattr(block, "text", "")]
        joined = "\n".join(texts).strip()
        if not joined:
            return {}
        try:
            payload = json.loads(joined)
        except json.JSONDecodeError:
            return {"result": joined}

    if not isinstance(payload, dict):
        return {"result": payload}
    if list(payload.keys()) == ["result"] and isinstance(payload["result"], dict):
        return payload["result"]
    return payload


class GitHubMCPHost:
    """MCP Host managing dynamic tool discovery and PAT-isolated tool execution."""

    def __init__(self) -> None:
        self._cached_tools: Optional[List[MCPTool]] = None

    @staticmethod
    def is_write_tool(tool_name: str) -> bool:
        """Return True if executing `tool_name` mutates remote GitHub state."""
        return tool_name in WRITE_TOOLS

    async def verify_pat(self, github_pat: str) -> Dict[str, Any]:
        """Validate a user-supplied GitHub PAT via `/user` and return safe identity metadata."""
        pat = (github_pat or "").strip()
        if not pat:
            raise ValueError("GitHub Personal Access Token cannot be empty.")

        data, headers = await _github_request("GET", "/user", github_pat=pat)
        raw_scopes = headers.get("x-oauth-scopes") or ""
        scopes = [s.strip() for s in raw_scopes.split(",") if s.strip()]
        return {
            "login": data.get("login"),
            "name": data.get("name") or data.get("login"),
            "avatar_url": data.get("avatar_url"),
            "scopes": scopes,
        }

    @asynccontextmanager
    async def _open_session(self) -> AsyncIterator[ClientSession]:
        """Open an initialized in-process MCP ClientSession over memory streams."""
        async with create_connected_server_and_client_session(github_mcp._mcp_server) as session:
            await session.initialize()
            yield session

    async def list_tools(self, include_write: bool = True, refresh: bool = False) -> List[MCPTool]:
        """Discover tool schemas from the FastMCP server via MCP JSON-RPC `tools/list`."""
        if self._cached_tools is None or refresh:
            async with self._open_session() as session:
                response = await session.list_tools()
                self._cached_tools = list(response.tools)

        if include_write:
            return list(self._cached_tools)
        return [t for t in self._cached_tools if not self.is_write_tool(t.name)]

    async def get_openai_tool_schemas(self, include_write: bool = True) -> List[Dict[str, Any]]:
        """Return OpenAI/Groq-compatible tool definitions discovered from MCP."""
        tools = await self.list_tools(include_write=include_write)
        return [_mcp_tool_to_openai_schema(t) for t in tools]

    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        github_pat: str,
        timeout_sec: float = _TOOL_TIMEOUT_SEC,
    ) -> Dict[str, Any]:
        """Execute an MCP tool call with strict per-task PAT ContextVar isolation and timeout."""
        pat = (github_pat or "").strip()
        if not pat:
            raise PermissionError("GitHub PAT is required to call GitHub MCP tools.")

        token_ref = _github_pat_ctx.set(pat)
        try:
            async def _run() -> Dict[str, Any]:
                async with self._open_session() as session:
                    result = await session.call_tool(tool_name, arguments or {})
                return _extract_call_result(result)

            return await asyncio.wait_for(_run(), timeout=timeout_sec)
        except asyncio.TimeoutError as exc:
            raise TimeoutError(f"GitHub MCP tool '{tool_name}' timed out after {timeout_sec}s.") from exc
        finally:
            _github_pat_ctx.reset(token_ref)


github_mcp_host = GitHubMCPHost()
