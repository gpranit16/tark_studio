"""TARK Studio — Pydantic Schemas for External Integrations (GitHub PAT Vault)."""

from typing import List, Optional
from pydantic import BaseModel, Field


class GitHubConnectRequest(BaseModel):
    """Payload containing a user-supplied GitHub Personal Access Token (validated, never logged)."""

    pat: str = Field(..., min_length=10, max_length=300)


class GitHubStatusResponse(BaseModel):
    """Safe connection status metadata exposed to the client (never includes credentials)."""

    connected: bool
    enabled: bool = True
    login: Optional[str] = None
    name: Optional[str] = None
    avatar_url: Optional[str] = None
    scopes: List[str] = Field(default_factory=list)
    session_token: Optional[str] = None


class GitHubDisconnectResponse(BaseModel):
    """Confirmation payload after revoking the active user's GitHub session connection."""

    connected: bool = False
    disconnected: bool = True
