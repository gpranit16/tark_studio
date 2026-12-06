"""Token-safe GitHub MCP payload compaction and indirect prompt-injection sanitization."""

import re
from typing import Any, Dict, List, Optional

_MAX_TEXT_CHARS = 1200
_MAX_SLICE_CHARS = 4200
_MAX_PATCH_CHARS = 1800

_NOISY_DIFF_PATTERNS = (
    "package-lock.json",
    "pnpm-lock.yaml",
    "yarn.lock",
    "poetry.lock",
    "cargo.lock",
    "go.sum",
    ".min.js",
    ".min.css",
    ".map",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".woff",
    ".woff2",
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.DOTALL)
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL)
_DELIM_BREAKOUT_RE = re.compile(r"</?untrusted_github_data[^>]*>", flags=re.IGNORECASE)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_github_text(text: Optional[str], max_chars: int = _MAX_TEXT_CHARS) -> str:
    """Neutralize indirect prompt-injection vectors from untrusted repo, issue, or PR text."""
    if not text:
        return ""
    cleaned = _SCRIPT_STYLE_RE.sub(" ", text)
    cleaned = _HTML_COMMENT_RE.sub(" ", cleaned)
    cleaned = _DELIM_BREAKOUT_RE.sub("", cleaned)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _CONTROL_CHARS_RE.sub("", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > max_chars:
        return cleaned[: max(0, max_chars - 3)].rstrip() + "..."
    return cleaned


def is_noisy_diff_file(filename: str) -> bool:
    """Return True for lockfiles, minified bundles, and binary assets that waste context tokens."""
    lowered = (filename or "").strip().lower()
    return any(lowered.endswith(suffix) or lowered == suffix for suffix in _NOISY_DIFF_PATTERNS)


def slice_file_lines(
    content: str,
    start_line: int = 1,
    end_line: int = 160,
    max_chars: int = _MAX_SLICE_CHARS,
) -> Dict[str, Any]:
    """Return a bounded, line-numbered code slice without dumping multi-thousand-line files."""
    if not content:
        return {
            "start_line": 1,
            "end_line": 0,
            "total_lines": 0,
            "has_more": False,
            "content": "",
        }

    lines = content.splitlines()
    total = len(lines)
    safe_start = max(1, min(int(start_line or 1), total))
    requested_end = max(safe_start, int(end_line or (safe_start + 159)))
    # Hard cap window to 220 lines per call so single reads stay well inside Groq TPM limits.
    safe_end = min(total, requested_end, safe_start + 219)

    numbered: List[str] = []
    used_chars = 0
    actual_end = safe_start - 1

    for idx in range(safe_start, safe_end + 1):
        clean_line = _CONTROL_CHARS_RE.sub("", _ZERO_WIDTH_RE.sub("", lines[idx - 1]))
        clean_line = _DELIM_BREAKOUT_RE.sub("", clean_line)
        formatted = f"L{idx}: {clean_line}"
        if used_chars + len(formatted) + 1 > max_chars and numbered:
            break
        if len(formatted) > max_chars:
            formatted = formatted[: max_chars - 3] + "..."
        numbered.append(formatted)
        used_chars += len(formatted) + 1
        actual_end = idx

    return {
        "start_line": safe_start,
        "end_line": actual_end,
        "total_lines": total,
        "has_more": actual_end < total,
        "content": "\n".join(numbered),
    }


def compact_repos(raw_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip GitHub repository metadata bloat while keeping identity, visibility, and branch."""
    compacted: List[Dict[str, Any]] = []
    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        compacted.append({
            "full_name": item.get("full_name"),
            "private": bool(item.get("private", False)),
            "description": sanitize_github_text(item.get("description"), max_chars=180),
            "language": item.get("language"),
            "default_branch": item.get("default_branch"),
            "stars": item.get("stargazers_count", 0),
            "updated_at": item.get("pushed_at") or item.get("updated_at"),
            "html_url": item.get("html_url"),
        })
    return compacted


def compact_tree(raw_entries: Any, max_entries: int = 120) -> Dict[str, Any]:
    """Normalize either GitHub contents list or recursive git tree payload into slim paths."""
    if isinstance(raw_entries, dict) and isinstance(raw_entries.get("tree"), list):
        items = raw_entries["tree"]
        truncated = bool(raw_entries.get("truncated", False))
    elif isinstance(raw_entries, list):
        items = raw_entries
        truncated = False
    elif isinstance(raw_entries, dict) and raw_entries.get("path"):
        items = [raw_entries]
        truncated = False
    else:
        return {"entries": [], "truncated": False}

    entries: List[Dict[str, Any]] = []
    for entry in items:
        if not isinstance(entry, dict):
            continue
        entries.append({
            "path": entry.get("path") or entry.get("name"),
            "type": "dir" if entry.get("type") in ("dir", "tree") else "file",
            "size": entry.get("size"),
        })
        if len(entries) >= max_entries:
            truncated = True
            break

    return {"entries": entries, "truncated": truncated or len(items) > len(entries)}


def compact_code_search(raw_payload: Dict[str, Any], limit: int = 8) -> Dict[str, Any]:
    """Keep matched paths, text fragments, and URLs while dropping repo boilerplate."""
    items = (raw_payload or {}).get("items") or []
    matches: List[Dict[str, Any]] = []
    for item in items[:limit]:
        if not isinstance(item, dict):
            continue
        fragments = [
            sanitize_github_text(tm.get("fragment"), max_chars=260)
            for tm in (item.get("text_matches") or [])[:2]
            if isinstance(tm, dict) and tm.get("fragment")
        ]
        matches.append({
            "path": item.get("path"),
            "html_url": item.get("html_url"),
            "fragments": fragments,
        })
    return {
        "total_count": int((raw_payload or {}).get("total_count") or len(matches)),
        "matches": matches,
    }


def compact_activity(raw_items: List[Dict[str, Any]], kind: str) -> List[Dict[str, Any]]:
    """Project commits, pull requests, or issues into uniform compact records."""
    out: List[Dict[str, Any]] = []
    for item in raw_items or []:
        if not isinstance(item, dict):
            continue
        if kind == "commits":
            commit = item.get("commit") or {}
            author_info = commit.get("author") or {}
            msg = (commit.get("message") or "").splitlines()[0] if commit.get("message") else ""
            out.append({
                "sha": (item.get("sha") or "")[:7],
                "message": sanitize_github_text(msg, max_chars=200),
                "author": author_info.get("name") or (item.get("author") or {}).get("login"),
                "date": author_info.get("date"),
                "html_url": item.get("html_url"),
            })
        else:
            out.append({
                "number": item.get("number"),
                "kind": "pr" if "pull_request" in item or kind == "prs" else "issue",
                "title": sanitize_github_text(item.get("title"), max_chars=220),
                "state": item.get("state"),
                "author": (item.get("user") or {}).get("login"),
                "comments": item.get("comments", 0),
                "updated_at": item.get("updated_at"),
                "html_url": item.get("html_url"),
            })
    return out


def compact_detail(
    detail: Dict[str, Any],
    kind: str,
    comments: Optional[List[Dict[str, Any]]] = None,
    files: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compact an issue or PR payload along with bounded comments and non-noisy file diffs."""
    result: Dict[str, Any] = {
        "number": detail.get("number"),
        "kind": kind,
        "title": sanitize_github_text(detail.get("title"), max_chars=240),
        "state": detail.get("state"),
        "author": (detail.get("user") or {}).get("login"),
        "body": sanitize_github_text(detail.get("body"), max_chars=1400),
        "created_at": detail.get("created_at"),
        "updated_at": detail.get("updated_at"),
        "html_url": detail.get("html_url"),
    }

    if kind == "pr":
        result["merged"] = bool(detail.get("merged", False))
        result["head"] = (detail.get("head") or {}).get("ref")
        result["base"] = (detail.get("base") or {}).get("ref")
        result["changed_files_count"] = detail.get("changed_files")

        compact_files: List[Dict[str, Any]] = []
        skipped_noisy = 0
        for f in files or []:
            if not isinstance(f, dict):
                continue
            fname = f.get("filename") or ""
            if is_noisy_diff_file(fname):
                skipped_noisy += 1
                continue
            patch = sanitize_github_text(f.get("patch"), max_chars=_MAX_PATCH_CHARS // 3)
            compact_files.append({
                "filename": fname,
                "status": f.get("status"),
                "additions": f.get("additions", 0),
                "deletions": f.get("deletions", 0),
                "patch": patch,
            })
            if len(compact_files) >= 8:
                break
        result["files"] = compact_files
        if skipped_noisy:
            result["skipped_noisy_files"] = skipped_noisy

    compact_comments: List[Dict[str, Any]] = []
    for c in (comments or [])[-6:]:
        if not isinstance(c, dict):
            continue
        compact_comments.append({
            "author": (c.get("user") or {}).get("login"),
            "created_at": c.get("created_at"),
            "body": sanitize_github_text(c.get("body"), max_chars=400),
        })
    result["recent_comments"] = compact_comments
    return result
