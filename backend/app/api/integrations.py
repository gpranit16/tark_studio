"""FastAPI Routes for Per-User Encrypted GitHub PAT Connections."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response, status

from app.config import settings
from app.mcp.client import github_mcp_host
from app.mcp.session_store import github_session_store
from app.schemas.integrations import (
    GitHubConnectRequest,
    GitHubDisconnectResponse,
    GitHubStatusResponse,
)

router = APIRouter(prefix="/api/v1/integrations/github", tags=["Integrations"])
logger = logging.getLogger(__name__)

GITHUB_SESSION_COOKIE = "tark_gh_session"
GITHUB_SESSION_HEADER = "x-github-session"


def extract_github_session_token(request: Request) -> Optional[str]:
    """Read opaque GitHub session token from explicit header or HttpOnly cookie."""
    header_tok = (request.headers.get(GITHUB_SESSION_HEADER) or "").strip()
    if header_tok:
        return header_tok
    cookie_tok = (request.cookies.get(GITHUB_SESSION_COOKIE) or "").strip()
    return cookie_tok or None


def _is_https_request(request: Request) -> bool:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "").lower()
    return proto == "https"


def _set_session_cookie(response: Response, session_token: str, request: Request) -> None:
    is_https = _is_https_request(request)
    response.set_cookie(
        key=GITHUB_SESSION_COOKIE,
        value=session_token,
        httponly=True,
        secure=is_https,
        samesite="none" if is_https else "lax",
        max_age=86400 * 7,
        path="/",
    )


@router.post("/connect", response_model=GitHubStatusResponse)
async def connect_github(payload: GitHubConnectRequest, request: Request, response: Response):
    """Verify a user's GitHub PAT via `/user` and persist it Fernet-encrypted per session."""
    if not settings.github_mcp_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="GitHub MCP integration is disabled on this server.",
        )

    try:
        identity = await github_mcp_host.verify_pat(payload.pat)
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("GitHub PAT verification failed due to upstream error.")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Failed to verify PAT with GitHub: {exc}",
        ) from exc

    existing_token = extract_github_session_token(request)
    stored = await github_session_store.connect(
        pat=payload.pat,
        identity=identity,
        existing_session_token=existing_token,
    )
    _set_session_cookie(response, stored["session_token"], request)
    return GitHubStatusResponse(
        connected=True,
        enabled=True,
        login=stored["login"],
        name=stored["name"],
        avatar_url=stored.get("avatar_url"),
        scopes=stored.get("scopes", []),
        session_token=stored["session_token"],
    )


@router.get("/status", response_model=GitHubStatusResponse)
async def github_status(request: Request):
    """Return safe GitHub connection status for the caller's session."""
    if not settings.github_mcp_enabled:
        return GitHubStatusResponse(connected=False, enabled=False)
    token = extract_github_session_token(request)
    status_info = await github_session_store.get_status(token)
    return GitHubStatusResponse(enabled=True, **status_info)


@router.delete("", response_model=GitHubDisconnectResponse)
async def disconnect_github(request: Request, response: Response):
    """Delete the caller's encrypted GitHub PAT session and clear the session cookie."""
    token = extract_github_session_token(request)
    disconnected = await github_session_store.disconnect(token)
    is_https = _is_https_request(request)
    response.delete_cookie(
        key=GITHUB_SESSION_COOKIE,
        path="/",
        secure=is_https,
        samesite="none" if is_https else "lax",
    )
    return GitHubDisconnectResponse(connected=False, disconnected=disconnected)
