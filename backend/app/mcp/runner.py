"""Bounded GitHub MCP agent runner with Redis read-through cache, parallel execution, and citations."""

import asyncio
import hashlib
import json
import logging
import time
from typing import Any, Callable, Dict, List, Optional

from app.ai.providers import complete_with_tools
from app.mcp.client import github_mcp_host
from app.rag.cache import redis_cache

logger = logging.getLogger(__name__)

_MAX_MCP_STEPS = 3
_MAX_MCP_CONTEXT_CHARS = 4200
_TOTAL_LOOP_BUDGET_SEC = 12.0
_READ_CACHE_TTL_SHORT = 60
_READ_CACHE_TTL_STATIC = 180


def _build_mcp_cache_key(github_login: str, tool_name: str, arguments: Dict[str, Any]) -> str:
    login_hash = hashlib.sha256((github_login or "anon").lower().encode("utf-8")).hexdigest()[:12]
    args_json = json.dumps(arguments or {}, sort_keys=True, ensure_ascii=False)
    args_hash = hashlib.sha256(args_json.encode("utf-8")).hexdigest()[:20]
    return f"tark:mcp:v1:{login_hash}:{tool_name}:{args_hash}"


async def _cached_read_tool_call(
    tool_name: str,
    arguments: Dict[str, Any],
    github_pat: str,
    github_login: str,
) -> tuple[Dict[str, Any], bool]:
    """Execute a read-only MCP tool with fail-open Redis read-through caching."""
    cache_key = _build_mcp_cache_key(github_login, tool_name, arguments)
    client = await redis_cache.get_client()

    if client is not None:
        try:
            raw = await client.get(cache_key)
            if raw:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, dict):
                    return parsed, True
        except Exception:
            pass

    result = await github_mcp_host.call_tool(tool_name, arguments, github_pat=github_pat)

    if client is not None and isinstance(result, dict):
        ttl = _READ_CACHE_TTL_STATIC if tool_name in ("get_repo_tree", "read_file_slice") else _READ_CACHE_TTL_SHORT
        try:
            await client.setex(cache_key, ttl, json.dumps(result, ensure_ascii=False).encode("utf-8"))
        except Exception:
            pass

    return result, False


def _append_citations(
    tool_name: str,
    args: Dict[str, Any],
    result: Dict[str, Any],
    citations: List[Dict[str, Any]],
    seen_urls: set[str],
) -> None:
    """Convert GitHub MCP outputs into clickable Verified Citations for CitationDrawer."""
    def _push(url: Optional[str], title: str, excerpt: str) -> None:
        if not url or url in seen_urls:
            return
        seen_urls.add(url)
        idx = len(citations) + 1
        citations.append({
            "document_id": f"github:{idx}",
            "document_name": "github.com",
            "viewer_page": idx,
            "book_page": None,
            "citation_label": f"[{idx}] {title}",
            "heading": title,
            "excerpt": excerpt[:1200],
            "url": url,
            "domain": "github.com",
            "title": title,
            "source_type": "github",
        })

    if tool_name == "read_file_slice":
        _push(
            result.get("html_url"),
            f"{result.get('repo', '')}/{result.get('path', '')} (L{result.get('start_line')}-L{result.get('end_line')})",
            result.get("content", ""),
        )
    elif tool_name == "list_my_repos":
        for repo in (result.get("repositories") or [])[:4]:
            _push(repo.get("html_url"), str(repo.get("full_name") or "Repository"), repo.get("description") or "")
    elif tool_name == "search_repo_code":
        for m in (result.get("matches") or [])[:4]:
            snippet = " | ".join(m.get("fragments") or [])
            _push(m.get("html_url"), f"{args.get('owner', '')}/{args.get('repo', '')}/{m.get('path', '')}", snippet)
    elif tool_name == "list_repo_activity":
        for item in (result.get("items") or [])[:4]:
            label = item.get("message") or item.get("title") or f"#{item.get('number', '')}"
            _push(item.get("html_url"), f"{args.get('owner', '')}/{args.get('repo', '')}: {label}", json.dumps(item))
    elif tool_name in ("get_pr_or_issue_detail", "create_issue"):
        title = result.get("title") or f"#{result.get('number', '')}"
        _push(result.get("html_url"), f"{args.get('owner', '')}/{args.get('repo', '')} #{result.get('number', '')}: {title}", result.get("body") or json.dumps(result))


async def run_github_mcp_loop(
    query: str,
    recent_turns: Optional[List[dict]],
    model: str,
    provider: str,
    github_pat: str,
    github_login: str,
    repo_hint: Optional[str] = None,
    writer: Optional[Callable] = None,
) -> Dict[str, Any]:
    """Run bounded parallel-capable GitHub MCP tool loop, staging any write call for HITL."""
    t0 = time.perf_counter()
    tools = await github_mcp_host.get_openai_tool_schemas(include_write=True)

    hint_line = f"Resolved target repository hint: `{repo_hint}`.\n" if repo_hint else ""
    planner_sys = (
        f"You are TARK Studio's GitHub MCP tool planner acting for authenticated GitHub user `@{github_login}`.\n"
        f"{hint_line}"
        "Call ONLY the minimum required tools to answer accurately:\n"
        "- If repository is unnamed and the user asks about their repos, call `list_my_repos`.\n"
        "- Prefer `get_repo_tree` / `search_repo_code` before `read_file_slice` so you only inspect exact files.\n"
        "- For commits, PRs, or issues, call `list_repo_activity` or `get_pr_or_issue_detail`.\n"
        "- Call `create_issue` ONLY when the user explicitly asked to open/create a GitHub issue.\n"
        "- Once you have gathered enough facts, stop calling tools and summarize concisely."
    )

    planner_messages: List[Dict[str, Any]] = [{"role": "system", "content": planner_sys}]
    if recent_turns:
        for m in [x for x in recent_turns[:-1] if x.get("role") in ("user", "assistant")][-3:]:
            snippet = (m.get("content") or "").strip()[:300]
            if snippet:
                planner_messages.append({"role": m["role"], "content": snippet})
    planner_messages.append({"role": "user", "content": query})

    citations: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()
    tool_trace: List[Dict[str, Any]] = []
    context_sections: List[str] = []
    pending_write: Optional[Dict[str, Any]] = None

    for step in range(_MAX_MCP_STEPS):
        if time.perf_counter() - t0 > _TOTAL_LOOP_BUDGET_SEC:
            break

        plan_res = await complete_with_tools(
            model=model,
            messages=planner_messages,
            tools=tools,
            provider=provider,
            writer=writer,
        )
        calls = plan_res.get("tool_calls") or []
        if not calls:
            break

        read_calls = [c for c in calls if not github_mcp_host.is_write_tool(c["name"])]
        write_calls = [c for c in calls if github_mcp_host.is_write_tool(c["name"])]

        # Record assistant tool_calls turn in planner conversation
        planner_messages.append({
            "role": "assistant",
            "content": plan_res.get("content") or "",
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                }
                for c in calls
            ],
        })

        # Execute read-only calls concurrently with Redis read-through caching
        if read_calls:
            if writer:
                writer({
                    "type": "agent_status",
                    "data": {
                        "phase": "calling_github_mcp",
                        "step": step + 1,
                        "tools": [c["name"] for c in read_calls],
                    },
                })

            async def _exec_one(call: Dict[str, Any]) -> Dict[str, Any]:
                tc_start = time.perf_counter()
                try:
                    res, was_cached = await _cached_read_tool_call(
                        call["name"], call["arguments"], github_pat=github_pat, github_login=github_login
                    )
                    return {
                        "call": call,
                        "ok": True,
                        "result": res,
                        "cached": was_cached,
                        "ms": round((time.perf_counter() - tc_start) * 1000, 1),
                    }
                except Exception as exc:
                    return {
                        "call": call,
                        "ok": False,
                        "error": str(exc),
                        "cached": False,
                        "ms": round((time.perf_counter() - tc_start) * 1000, 1),
                    }

            outcomes = await asyncio.gather(*(_exec_one(c) for c in read_calls))
            for item in outcomes:
                call = item["call"]
                tool_name = call["name"]
                tool_trace.append({
                    "tool": tool_name,
                    "ok": item["ok"],
                    "cached": item["cached"],
                    "latency_ms": item["ms"],
                })
                if item["ok"]:
                    res_dict = item["result"]
                    _append_citations(tool_name, call["arguments"], res_dict, citations, seen_urls)
                    serialized = json.dumps(res_dict, ensure_ascii=False)
                else:
                    serialized = json.dumps({"error": item["error"]}, ensure_ascii=False)

                # Trim oversized single tool payload before adding back to planner / synthesis context
                trimmed = serialized[:2200] + ("..." if len(serialized) > 2200 else "")
                context_sections.append(f"[MCP Tool: {tool_name}({json.dumps(call['arguments'])})]\n{trimmed}")
                planner_messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": trimmed,
                })

        # Stage the first mutating write call for LangGraph HITL interrupt() approval
        if write_calls:
            wc = write_calls[0]
            args = dict(wc.get("arguments") or {})
            if repo_hint and "/" in repo_hint and (not args.get("owner") or not args.get("repo")):
                parts = repo_hint.split("/", 1)
                args.setdefault("owner", parts[0])
                args.setdefault("repo", parts[1])
            pending_write = {
                "tool": wc["name"],
                "arguments": args,
                "repo": f"{args.get('owner', '')}/{args.get('repo', '')}".strip("/"),
            }
            break

    # Enforce strict final context character cap
    joined_parts: List[str] = []
    total_chars = 0
    for block in context_sections:
        if total_chars + len(block) > _MAX_MCP_CONTEXT_CHARS and joined_parts:
            break
        joined_parts.append(block)
        total_chars += len(block)

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "context_block": "\n\n".join(joined_parts),
        "citations": citations,
        "tool_trace": tool_trace,
        "pending_write": pending_write,
        "latency_ms": latency_ms,
    }


async def execute_approved_github_write(
    pending_write: Dict[str, Any],
    decision: Any,
    github_pat: str,
) -> Dict[str, Any]:
    """Execute or cancel a staged GitHub write action after HITL resume."""
    tool_name = str(pending_write.get("tool") or "create_issue")
    base_args = dict(pending_write.get("arguments") or {})

    approved = False
    edited_args: Dict[str, Any] = {}
    if isinstance(decision, dict):
        approved = bool(decision.get("approved", False))
        if isinstance(decision.get("arguments"), dict):
            edited_args = decision["arguments"]
    elif isinstance(decision, bool):
        approved = decision

    final_args = {**base_args, **edited_args}
    if not approved:
        return {
            "executed": False,
            "summary": f"User cancelled `{tool_name}` on `{pending_write.get('repo', 'repository')}`. No changes were made on GitHub.",
            "citation": None,
        }

    result = await github_mcp_host.call_tool(tool_name, final_args, github_pat=github_pat)
    citations: List[Dict[str, Any]] = []
    _append_citations(tool_name, final_args, result, citations, set())
    return {
        "executed": True,
        "summary": f"Created issue via `{tool_name}`: {json.dumps(result, ensure_ascii=False)}",
        "citation": citations[0] if citations else None,
        "result": result,
    }
