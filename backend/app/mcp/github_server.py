"""TARK Studio — In-Process FastMCP GitHub Server with Per-Request PAT Isolation."""

import asyncio
import contextvars
import logging
import re
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import quote

import httpx
from mcp.server.fastmcp import FastMCP

from app.mcp.compactor import (
    compact_activity,
    compact_code_search,
    compact_detail,
    compact_repos,
    compact_tree,
    sanitize_github_text,
    slice_file_lines,
)

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]{1,100}$")
_REQUEST_TIMEOUT_SEC = 6.0

# Credential isolation: PAT is bound per async task outside tool parameters so
# the LLM schema and prompt context never see or handle secret tokens.
_github_pat_ctx: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "_github_pat_ctx", default=None
)

_http_client: Optional[httpx.AsyncClient] = None

github_mcp = FastMCP(
    name="tark-github-mcp",
    instructions=(
        "Token-compacted GitHub MCP server for inspecting repositories, code slices, "
        "commits, issues, and pull requests using the caller's scoped credentials."
    ),
)


def get_github_http_client() -> httpx.AsyncClient:
    """Return pooled async httpx client for GitHub REST calls."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            base_url=GITHUB_API_BASE,
            timeout=httpx.Timeout(_REQUEST_TIMEOUT_SEC, connect=2.5),
            limits=httpx.Limits(max_keepalive_connections=10, max_connections=20, keepalive_expiry=30.0),
            follow_redirects=True,
        )
    return _http_client


async def close_github_http_client() -> None:
    """Close pooled GitHub HTTP client gracefully during application shutdown."""
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
    _http_client = None


def _require_pat() -> str:
    pat = (_github_pat_ctx.get() or "").strip()
    if not pat:
        raise PermissionError(
            "GitHub PAT is not connected for this session. Connect your Personal Access Token to enable GitHub tools."
        )
    return pat


def _validate_segment(value: str, label: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned or cleaned in (".", "..") or not _SEGMENT_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid GitHub {label}: '{cleaned}'.")
    return cleaned


def _validate_repo_path(path: str) -> str:
    cleaned = (path or "").strip().lstrip("/")
    if not cleaned:
        return ""
    if ".." in cleaned.split("/") or "://" in cleaned or "?" in cleaned or "#" in cleaned:
        raise ValueError(f"Unsafe repository file path: '{path}'.")
    return cleaned


async def _github_request(
    method: str,
    endpoint: str,
    *,
    github_pat: Optional[str] = None,
    params: Optional[Dict[str, Any]] = None,
    json_body: Optional[Dict[str, Any]] = None,
    accept: str = "application/vnd.github+json",
    expect_text: bool = False,
) -> tuple[Any, httpx.Headers]:
    """Execute an authenticated GitHub REST request with explicit status error mapping."""
    pat = (github_pat or "").strip() or _require_pat()
    headers = {
        "Authorization": f"Bearer {pat}",
        "Accept": accept,
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "TARK-Studio-MCP/1.0",
    }
    client = get_github_http_client()
    resp = await client.request(method, endpoint, headers=headers, params=params, json=json_body)

    if resp.status_code == 401:
        raise PermissionError("GitHub PAT is invalid or expired (HTTP 401).")
    if resp.status_code == 403:
        remaining = resp.headers.get("x-ratelimit-remaining")
        if remaining == "0":
            raise RuntimeError("GitHub API rate limit exceeded for this PAT (HTTP 403).")
        raise PermissionError("GitHub PAT lacks required scope or permission for this resource (HTTP 403).")
    if resp.status_code == 404:
        raise ValueError(f"GitHub resource not found or inaccessible with current PAT: {endpoint}")
    if resp.status_code == 422:
        raise ValueError(f"GitHub rejected query or payload (HTTP 422): {resp.text[:240]}")
    if resp.status_code >= 400:
        raise RuntimeError(f"GitHub API error HTTP {resp.status_code}: {resp.text[:240]}")

    payload: Any = resp.text if expect_text else (resp.json() if resp.content else {})
    return payload, resp.headers


@github_mcp.tool()
async def list_my_repos(
    visibility: Literal["all", "public", "private"] = "all",
    limit: int = 10,
) -> Dict[str, Any]:
    """List repositories accessible to the connected user's PAT, sorted by most recently updated."""
    safe_limit = max(1, min(int(limit or 10), 25))
    data, _ = await _github_request(
        "GET",
        "/user/repos",
        params={"visibility": visibility, "sort": "pushed", "direction": "desc", "per_page": safe_limit},
    )
    repos = compact_repos(data if isinstance(data, list) else [])
    return {"count": len(repos), "repositories": repos}


@github_mcp.tool()
async def get_repo_tree(
    owner: str,
    repo: str,
    path: str = "",
    ref: str = "",
) -> Dict[str, Any]:
    """List files and subdirectories in a GitHub repository path (paths and sizes only)."""
    o = _validate_segment(owner, "owner")
    r = _validate_segment(repo, "repo")
    clean_path = _validate_repo_path(path)

    if not clean_path and not ref:
        repo_meta, _ = await _github_request("GET", f"/repos/{o}/{r}")
        branch = (repo_meta or {}).get("default_branch") or "main"
        tree_data, _ = await _github_request(
            "GET",
            f"/repos/{o}/{r}/git/trees/{quote(branch, safe='')}",
            params={"recursive": "1"},
        )
        result = compact_tree(tree_data, max_entries=120)
        result["repo"] = f"{o}/{r}"
        result["ref"] = branch
        return result

    encoded_path = "/".join(quote(seg, safe="") for seg in clean_path.split("/")) if clean_path else ""
    endpoint = f"/repos/{o}/{r}/contents/{encoded_path}" if encoded_path else f"/repos/{o}/{r}/contents"
    params = {"ref": ref.strip()} if ref and ref.strip() else None
    data, _ = await _github_request("GET", endpoint, params=params)
    result = compact_tree(data, max_entries=120)
    result["repo"] = f"{o}/{r}"
    if ref:
        result["ref"] = ref.strip()
    return result


@github_mcp.tool()
async def search_repo_code(
    owner: str,
    repo: str,
    query: str,
    limit: int = 8,
) -> Dict[str, Any]:
    """Search code across a specific GitHub repository and return matched file paths and snippets."""
    o = _validate_segment(owner, "owner")
    r = _validate_segment(repo, "repo")
    clean_q = (query or "").strip()
    if not clean_q:
        raise ValueError("Search query cannot be empty.")
    safe_limit = max(1, min(int(limit or 8), 15))
    data, _ = await _github_request(
        "GET",
        "/search/code",
        params={"q": f"{clean_q} repo:{o}/{r}", "per_page": safe_limit},
        accept="application/vnd.github.text-match+json",
    )
    out = compact_code_search(data if isinstance(data, dict) else {}, limit=safe_limit)
    out["repo"] = f"{o}/{r}"
    return out


@github_mcp.tool()
async def read_file_slice(
    owner: str,
    repo: str,
    path: str,
    start_line: int = 1,
    end_line: int = 160,
    ref: str = "",
) -> Dict[str, Any]:
    """Read a bounded line range from a repository file (returns line-numbered text + GitHub URL)."""
    o = _validate_segment(owner, "owner")
    r = _validate_segment(repo, "repo")
    clean_path = _validate_repo_path(path)
    if not clean_path:
        raise ValueError("File path cannot be empty.")

    encoded_path = "/".join(quote(seg, safe="") for seg in clean_path.split("/"))
    params = {"ref": ref.strip()} if ref and ref.strip() else None
    raw_text, _ = await _github_request(
        "GET",
        f"/repos/{o}/{r}/contents/{encoded_path}",
        params=params,
        accept="application/vnd.github.raw+json",
        expect_text=True,
    )
    sliced = slice_file_lines(raw_text, start_line=start_line, end_line=end_line)
    branch_part = quote(ref.strip(), safe="") if ref and ref.strip() else "HEAD"
    sliced["repo"] = f"{o}/{r}"
    sliced["path"] = clean_path
    sliced["html_url"] = (
        f"https://github.com/{o}/{r}/blob/{branch_part}/{clean_path}"
        f"#L{sliced['start_line']}-L{max(sliced['start_line'], sliced['end_line'])}"
    )
    return sliced


@github_mcp.tool()
async def list_repo_activity(
    owner: str,
    repo: str,
    kind: Literal["commits", "prs", "issues"] = "commits",
    state: Literal["open", "closed", "all"] = "open",
    limit: int = 8,
) -> Dict[str, Any]:
    """List recent commits, pull requests, or issues in a repository with compact metadata."""
    o = _validate_segment(owner, "owner")
    r = _validate_segment(repo, "repo")
    safe_limit = max(1, min(int(limit or 8), 20))

    if kind == "commits":
        data, _ = await _github_request(
            "GET", f"/repos/{o}/{r}/commits", params={"per_page": safe_limit}
        )
        items = compact_activity(data if isinstance(data, list) else [], kind="commits")
    elif kind == "prs":
        data, _ = await _github_request(
            "GET", f"/repos/{o}/{r}/pulls", params={"state": state, "per_page": safe_limit}
        )
        items = compact_activity(data if isinstance(data, list) else [], kind="prs")
    else:
        # GitHub's /issues endpoint includes PRs, so over-fetch and filter out PRs cleanly.
        data, _ = await _github_request(
            "GET", f"/repos/{o}/{r}/issues", params={"state": state, "per_page": min(30, safe_limit * 2)}
        )
        pure_issues = [i for i in (data if isinstance(data, list) else []) if "pull_request" not in i][:safe_limit]
        items = compact_activity(pure_issues, kind="issues")

    return {"repo": f"{o}/{r}", "kind": kind, "count": len(items), "items": items}


@github_mcp.tool()
async def get_pr_or_issue_detail(
    owner: str,
    repo: str,
    number: int,
    kind: Literal["pr", "issue"] = "pr",
) -> Dict[str, Any]:
    """Fetch full details, recent comments, and filtered code diffs (for PRs) of an issue or PR."""
    o = _validate_segment(owner, "owner")
    r = _validate_segment(repo, "repo")
    num = int(number)
    if num <= 0:
        raise ValueError("PR/issue number must be positive.")

    if kind == "pr":
        detail, comments, files = await asyncio.gather(
            _github_request("GET", f"/repos/{o}/{r}/pulls/{num}"),
            _github_request("GET", f"/repos/{o}/{r}/issues/{num}/comments", params={"per_page": 10}),
            _github_request("GET", f"/repos/{o}/{r}/pulls/{num}/files", params={"per_page": 20}),
        )
        return compact_detail(
            detail[0] if isinstance(detail[0], dict) else {},
            kind="pr",
            comments=comments[0] if isinstance(comments[0], list) else [],
            files=files[0] if isinstance(files[0], list) else [],
        )

    detail, comments = await asyncio.gather(
        _github_request("GET", f"/repos/{o}/{r}/issues/{num}"),
        _github_request("GET", f"/repos/{o}/{r}/issues/{num}/comments", params={"per_page": 10}),
    )
    return compact_detail(
        detail[0] if isinstance(detail[0], dict) else {},
        kind="issue",
        comments=comments[0] if isinstance(comments[0], list) else [],
    )


@github_mcp.tool()
async def create_issue(
    owner: str,
    repo: str,
    title: str,
    body: str = "",
) -> Dict[str, Any]:
    """Create a new GitHub issue in a repository (WRITE ACTION — gated by user approval)."""
    o = _validate_segment(owner, "owner")
    r = _validate_segment(repo, "repo")
    clean_title = sanitize_github_text(title, max_chars=240)
    if not clean_title:
        raise ValueError("Issue title cannot be empty.")
    clean_body = sanitize_github_text(body, max_chars=4000)

    data, _ = await _github_request(
        "POST",
        f"/repos/{o}/{r}/issues",
        json_body={"title": clean_title, "body": clean_body},
    )
    return {
        "number": data.get("number"),
        "title": data.get("title"),
        "state": data.get("state"),
        "html_url": data.get("html_url"),
    }
