"""TARK Studio — Zero-Hardcoding LLM Intent Router for Direct, Web Search, and GitHub MCP.

Uses a single fast Groq LPU structured JSON classification call with current date awareness
and conversation context to decide without keyword hardcoding whether a query requires:
- "direct": Direct LLM synthesis (zero tool latency)
- "web": Live external web search
- "github_mcp": Authenticated user's GitHub MCP tools (code, commits, PRs, issues)
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

from app.config import settings
from app.ai.providers import get_groq_client

logger = logging.getLogger(__name__)

_INTENT_TIMEOUT_SEC = 4.0
_REPO_HINT_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_intent_groq_client = None
_intent_groq_key: Optional[str] = None


def _get_pooled_intent_client():
    """Reuse pooled AsyncGroq client so intent classification avoids per-call TLS handshakes."""
    global _intent_groq_client, _intent_groq_key
    if _intent_groq_client is None or _intent_groq_key != settings.groq_api_key:
        _intent_groq_client = get_groq_client()
        _intent_groq_key = settings.groq_api_key
    return _intent_groq_client


async def close_intent_client() -> None:
    """Close pooled intent client gracefully during shutdown."""
    global _intent_groq_client, _intent_groq_key
    if _intent_groq_client is not None:
        try:
            await _intent_groq_client.close()
        except Exception:
            pass
        finally:
            _intent_groq_client = None
            _intent_groq_key = None


def _sanitize_target_domains(raw_domains: Any) -> List[str]:
    """Validate and normalize LLM-suggested authoritative root domains (max 4)."""
    from urllib.parse import urlparse

    if not isinstance(raw_domains, list):
        return []
    cleaned: List[str] = []
    seen: set[str] = set()
    blocked_social = ("facebook.com", "linkedin.com", "instagram.com", "pinterest.com", "tiktok.com")
    for item in raw_domains:
        val = str(item or "").strip().lower()
        if not val:
            continue
        if "://" in val:
            val = urlparse(val).netloc.lower()
        val = val.split("/")[0].split(":")[0].strip()
        if val.startswith("www."):
            val = val[4:]
        if not val or val in seen or any(b in val for b in blocked_social):
            continue
        if re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", val) and len(val) <= 80:
            seen.add(val)
            cleaned.append(val)
            if len(cleaned) >= 4:
                break
    return cleaned


def _sanitize_repo_hint(raw_hint: Any) -> Optional[str]:
    """Validate `owner/repo` format when the router resolves a repository target."""
    val = str(raw_hint or "").strip().strip("`\"'")
    if "github.com/" in val:
        val = val.split("github.com/", 1)[1].strip("/")
    parts = [p for p in val.split("/") if p]
    if len(parts) >= 2:
        candidate = f"{parts[0]}/{parts[1]}"
        if _REPO_HINT_RE.fullmatch(candidate):
            return candidate
    return None


class IntentDecision(BaseModel):
    """Structured routing decision emitted by the unified LLM intent classifier."""

    route: Literal["direct", "web", "github_mcp"] = "direct"
    needs_web_search: bool = False
    needs_github_mcp: bool = False
    repo_hint: Optional[str] = None
    github_intent: Optional[Literal["read", "write"]] = None
    search_queries: List[str] = Field(default_factory=list, max_length=2)
    target_domains: List[str] = Field(default_factory=list, max_length=4)
    topic: Literal["general", "news", "finance"] = "general"
    reason: str = ""
    latency_ms: float = 0.0

    @model_validator(mode="after")
    def _sync_route_flags(self) -> "IntentDecision":
        """Keep legacy boolean flags and unified `route` mutually consistent."""
        if self.route == "direct":
            if self.needs_github_mcp:
                self.route = "github_mcp"
            elif self.needs_web_search:
                self.route = "web"
        elif self.route == "web":
            self.needs_web_search = True
        elif self.route == "github_mcp":
            self.needs_github_mcp = True
        return self


def _build_intent_system_prompt(
    today_iso: str,
    month_year: str,
    github_connected: bool = False,
    github_login: Optional[str] = None,
    web_enabled: bool = True,
) -> str:
    if github_connected:
        acct = f"@{github_login}" if github_login else "connected account"
        github_section = (
            f"\nGitHub MCP Integration IS ACTIVE for user `{acct}`.\n"
            'Set `route="github_mcp"` when the user asks to inspect, list, search, debug, review, or modify '
            "GitHub repositories, repository files/code, commits, pull requests, issues, diffs, branches, or CI/release activity "
            "(including elliptic follow-ups referencing a repository discussed in prior turns, or personal queries like "
            '"my repos", "my latest repo", "open PRs in X").\n'
            "- `repo_hint`: Extract or resolve `owner/repo` from the latest message or recent conversation history if clear; "
            'otherwise null (tools can still call `list_my_repos` for the connected user).\n'
            '- `github_intent`: `"write"` ONLY if the user explicitly asks to create/open a new GitHub issue; otherwise `"read"`.\n'
            "CRITICAL DISAMBIGUATION:\n"
            '- Use `route="github_mcp"` for repository code/commits/PRs/issues inspection (even for public repos when inspecting repo internals).\n'
            '- Use `route="web"` for general live news, market/stock data, general product announcements, or broad web articles unrelated to inspecting a repo.\n'
        )
    else:
        github_section = (
            "\nGitHub MCP Integration is NOT connected for this user. NEVER emit `route=\"github_mcp\"`; "
            'only emit `route="web"` or `route="direct"`.\n'
        )

    web_rule = (
        f'Set `route="web"` (and `needs_web_search=true`) ONLY when live/real-time/post-cutoff external web search is needed:\n'
        f"- Current events, recent news, live prices/stocks/weather/sports, recent AI/software releases up to {today_iso}.\n"
        "- Mutable/evolving statistics, career totals, records, awards, or active status (\"till today\", \"to date\", \"so far\", \"latest\").\n"
        "- Explicit requests to look up, search, check, or verify specific external websites or changing data.\n"
        if web_enabled
        else "Web search is currently disabled. NEVER emit `route=\"web\"`.\n"
    )

    return (
        "You are an agentic query-routing and search-planning engine for an AI assistant.\n"
        f"Current UTC date: {today_iso} ({month_year}).\n\n"
        "Choose ONE `route`: `\"direct\"`, `\"web\"`, or `\"github_mcp\"`.\n\n"
        + web_rule
        + github_section
        + '\nSet `route="direct"` when:\n'
        "- Timeless programming/debugging concepts, math, algorithms, architecture advice, writing/editing, translation, "
        "brainstorming, greetings, or well-established general knowledge.\n\n"
        "When `route=\"web\"`:\n"
        '- `topic`: `"news"` ONLY for breaking news/headlines/match recaps; `"finance"` ONLY for live market prices/earnings; '
        'otherwise `"general"` DEFAULT (including cumulative records, rankings, model specs/releases).\n'
        f'- `search_queries`: 2 complementary standalone descriptive phrases (3-7 words each). Anchor dated latest/news Query 1 with "{month_year}"; '
        'for cumulative career stats use "[subject] total [metric] career stats". Query 2 targets official docs or primary reference records.\n'
        "- `target_domains`: 2-4 authoritative root domains suited for THIS query.\n"
        "- Resolve pronouns and elliptic follow-ups against the active conversation subject.\n\n"
        "Respond strictly with valid JSON matching:\n"
        '{"route": "direct"|"web"|"github_mcp", "needs_web_search": bool, "repo_hint": "owner/repo"|null, '
        '"github_intent": "read"|"write"|null, "search_queries": ["..."], "target_domains": ["..."], '
        '"topic": "general"|"news"|"finance", "reason": "brief"}'
    )


def _is_obvious_non_web_query(query: str) -> bool:
    """Zero-latency fast path skipping LLM intent check for greetings, code blocks, and pure math."""
    q = (query or "").strip()
    if not q:
        return True
    if "```" in q or "traceback (most recent call last)" in q.lower():
        return True
    if re.fullmatch(r"(?i)(hi|hello|hey|yo|thanks|thank you|ok|okay|cool|great|bye|good morning|good night)[!.\s]*", q):
        return True
    if re.fullmatch(r"[\d\s+\-*/^=().,%xXyY]+", q) and len(q) <= 40:
        return True
    return False


async def classify_web_intent(
    query: str,
    recent_turns: Optional[List[dict]] = None,
    today_iso: Optional[str] = None,
    github_connected: bool = False,
    github_login: Optional[str] = None,
    web_enabled: bool = True,
) -> IntentDecision:
    """Classify query intent across direct LLM, Web Search, and GitHub MCP using Groq JSON mode.

    Fails open to route='direct' on timeout or error so normal chat is never blocked.
    """
    t0 = time.perf_counter()
    cleaned_q = (query or "").strip()
    if not cleaned_q or not settings.groq_api_key:
        return IntentDecision(route="direct", needs_web_search=False, reason="empty_or_unconfigured")
    if _is_obvious_non_web_query(cleaned_q):
        return IntentDecision(route="direct", needs_web_search=False, reason="fast_path_non_web", latency_ms=0.1)

    now_dt = datetime.now(timezone.utc)
    date_str = today_iso or now_dt.strftime("%Y-%m-%d")
    try:
        month_year = datetime.strptime(date_str[:10], "%Y-%m-%d").strftime("%B %Y")
    except Exception:
        month_year = now_dt.strftime("%B %Y")

    context_lines: List[str] = []
    if recent_turns:
        tail = [m for m in recent_turns[:-1] if m.get("role") in ("user", "assistant")][-4:]
        for m in tail:
            role_label = "User" if m.get("role") == "user" else "Assistant"
            snippet = (m.get("content") or "").strip()[:300]
            if snippet:
                context_lines.append(f"{role_label}: {snippet}")

    user_prompt = ""
    if context_lines:
        user_prompt += "Recent conversation context:\n" + "\n".join(context_lines) + "\n\n"
    user_prompt += f"Latest user message:\n{cleaned_q}"

    try:
        client = _get_pooled_intent_client()
        extra_kwargs = {}
        if "gpt-oss" in settings.intent_router_model.lower():
            extra_kwargs["reasoning_effort"] = "low"
        completion = await client.chat.completions.create(
            model=settings.intent_router_model,
            messages=[
                {
                    "role": "system",
                    "content": _build_intent_system_prompt(
                        date_str,
                        month_year,
                        github_connected=github_connected,
                        github_login=github_login,
                        web_enabled=web_enabled,
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=280,
            response_format={"type": "json_object"},
            timeout=_INTENT_TIMEOUT_SEC,
            **extra_kwargs,
        )
        raw_content = (completion.choices[0].message.content or "").strip()
        try:
            parsed = json.loads(raw_content)
        except json.JSONDecodeError:
            start = raw_content.find("{")
            end = raw_content.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw_content[start : end + 1])
            else:
                raise

        raw_route = str(parsed.get("route") or "").strip().lower()
        needs_web_flag = bool(parsed.get("needs_web_search", False))
        if raw_route not in ("direct", "web", "github_mcp"):
            raw_route = "web" if needs_web_flag else "direct"

        if raw_route == "github_mcp" and not github_connected:
            raw_route = "web" if (web_enabled and needs_web_flag) else "direct"
        if raw_route == "web" and not web_enabled:
            raw_route = "direct"

        needs_web = raw_route == "web"
        needs_github = raw_route == "github_mcp"

        raw_queries = parsed.get("search_queries") or []
        if isinstance(raw_queries, str):
            raw_queries = [raw_queries]
        clean_queries = [str(q).strip() for q in raw_queries if str(q).strip()][:2]
        if needs_web and not clean_queries:
            clean_queries = [cleaned_q]
        clean_domains = _sanitize_target_domains(parsed.get("target_domains")) if needs_web else []

        topic = parsed.get("topic", "general")
        if topic not in ("general", "news", "finance"):
            topic = "general"

        repo_hint = _sanitize_repo_hint(parsed.get("repo_hint")) if needs_github else None
        gh_intent = parsed.get("github_intent")
        if needs_github and gh_intent not in ("read", "write"):
            gh_intent = "read"

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        return IntentDecision(
            route=raw_route,
            needs_web_search=needs_web,
            needs_github_mcp=needs_github,
            repo_hint=repo_hint,
            github_intent=gh_intent if needs_github else None,
            search_queries=clean_queries if needs_web else [],
            target_domains=clean_domains,
            topic=topic,
            reason=str(parsed.get("reason", ""))[:200],
            latency_ms=latency_ms,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.warning(f"[IntentRouter] Falling back to direct LLM response ({exc}) in {latency_ms}ms.")
        return IntentDecision(
            route="direct",
            needs_web_search=False,
            needs_github_mcp=False,
            search_queries=[],
            reason=f"fail_open: {exc}",
            latency_ms=latency_ms,
        )


classify_agent_intent = classify_web_intent
