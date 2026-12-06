"""Per-session Fernet-encrypted GitHub PAT vault backed by PostgreSQL + fail-open Redis."""

import base64
import hashlib
import json
import logging
import secrets
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken
from sqlalchemy import delete, select

from app.config import settings
from app.database import GitHubConnection, async_session_factory
from app.rag.cache import redis_cache

logger = logging.getLogger(__name__)

_SESSION_TTL_SECONDS = 86400  # 24h Redis cache mirror; DB holds durable encrypted row until disconnected
_EPHEMERAL_KEY: Optional[bytes] = None
_WARNED_EPHEMERAL = False


def _get_fernet() -> Fernet:
    """Resolve Fernet cipher from GITHUB_ENCRYPTION_KEY or an ephemeral runtime key."""
    global _EPHEMERAL_KEY, _WARNED_EPHEMERAL
    configured = (settings.github_encryption_key or "").strip()
    if configured:
        try:
            return Fernet(configured.encode("utf-8"))
        except Exception:
            derived = base64.urlsafe_b64encode(hashlib.sha256(configured.encode("utf-8")).digest())
            return Fernet(derived)

    if not _WARNED_EPHEMERAL and settings.app_env == "production":
        logger.warning(
            "GITHUB_ENCRYPTION_KEY is not set in production; using ephemeral runtime key "
            "(connected GitHub sessions will reset across restarts/workers)."
        )
        _WARNED_EPHEMERAL = True

    if _EPHEMERAL_KEY is None:
        _EPHEMERAL_KEY = Fernet.generate_key()
    return Fernet(_EPHEMERAL_KEY)


def _hash_session_token(session_token: str) -> str:
    return hashlib.sha256(session_token.encode("utf-8")).hexdigest()


def _redis_session_key(session_hash: str) -> str:
    return f"tark:gh_sess:{session_hash}"


class GitHubSessionStore:
    """Manages encrypted per-user GitHub PAT connections isolated by opaque session token."""

    @staticmethod
    def encrypt_pat(pat: str) -> str:
        return _get_fernet().encrypt(pat.encode("utf-8")).decode("utf-8")

    @staticmethod
    def decrypt_pat(ciphertext: str) -> Optional[str]:
        if not ciphertext:
            return None
        try:
            return _get_fernet().decrypt(ciphertext.encode("utf-8")).decode("utf-8")
        except InvalidToken:
            return None

    async def _cache_record(self, session_hash: str, record: Dict[str, Any]) -> None:
        client = await redis_cache.get_client()
        if client is None:
            return
        try:
            await client.setex(
                _redis_session_key(session_hash),
                _SESSION_TTL_SECONDS,
                json.dumps(record).encode("utf-8"),
            )
        except Exception:
            pass

    async def _read_cached_record(self, session_hash: str) -> Optional[Dict[str, Any]]:
        client = await redis_cache.get_client()
        if client is None:
            return None
        try:
            raw = await client.get(_redis_session_key(session_hash))
            if not raw:
                return None
            parsed = json.loads(raw.decode("utf-8"))
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    async def _delete_cached_record(self, session_hash: str) -> None:
        client = await redis_cache.get_client()
        if client is None:
            return
        try:
            await client.delete(_redis_session_key(session_hash))
        except Exception:
            pass

    async def connect(
        self,
        pat: str,
        identity: Dict[str, Any],
        existing_session_token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Encrypt and persist a verified user PAT, returning an opaque session token & safe metadata."""
        clean_pat = (pat or "").strip()
        if not clean_pat:
            raise ValueError("GitHub PAT cannot be empty.")

        session_token = (existing_session_token or "").strip() or secrets.token_urlsafe(32)
        session_hash = _hash_session_token(session_token)
        encrypted = self.encrypt_pat(clean_pat)
        now = datetime.now(timezone.utc)

        login = str(identity.get("login") or "").strip()
        name = str(identity.get("name") or login).strip()
        avatar_url = identity.get("avatar_url")
        scopes = list(identity.get("scopes") or [])

        async with async_session_factory() as session:
            stmt = select(GitHubConnection).where(GitHubConnection.session_key_hash == session_hash)
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                row = GitHubConnection(
                    id=uuid.uuid4(),
                    session_key_hash=session_hash,
                    github_login=login,
                    github_name=name,
                    avatar_url=avatar_url,
                    scopes=scopes,
                    encrypted_pat=encrypted,
                    created_at=now,
                    updated_at=now,
                    last_used_at=now,
                )
                session.add(row)
            else:
                row.github_login = login
                row.github_name = name
                row.avatar_url = avatar_url
                row.scopes = scopes
                row.encrypted_pat = encrypted
                row.updated_at = now
                row.last_used_at = now
            await session.commit()

        await self._cache_record(
            session_hash,
            {
                "login": login,
                "name": name,
                "avatar_url": avatar_url,
                "scopes": scopes,
                "encrypted_pat": encrypted,
            },
        )
        return {
            "connected": True,
            "session_token": session_token,
            "login": login,
            "name": name,
            "avatar_url": avatar_url,
            "scopes": scopes,
        }

    async def _load_record(self, session_token: str) -> Optional[Dict[str, Any]]:
        clean = (session_token or "").strip()
        if not clean:
            return None
        session_hash = _hash_session_token(clean)

        cached = await self._read_cached_record(session_hash)
        if cached and cached.get("encrypted_pat"):
            if self.decrypt_pat(cached["encrypted_pat"]) is not None:
                return cached
            await self._delete_cached_record(session_hash)

        async with async_session_factory() as session:
            stmt = select(GitHubConnection).where(GitHubConnection.session_key_hash == session_hash)
            row = (await session.execute(stmt)).scalar_one_or_none()
            if row is None:
                return None

            # Invalidate cleanly if encryption key rotated / ephemeral key changed.
            if self.decrypt_pat(row.encrypted_pat) is None:
                await session.delete(row)
                await session.commit()
                return None

            record = {
                "login": row.github_login,
                "name": row.github_name or row.github_login,
                "avatar_url": row.avatar_url,
                "scopes": list(row.scopes or []),
                "encrypted_pat": row.encrypted_pat,
            }
            await self._cache_record(session_hash, record)
            return record

    async def get_status(self, session_token: Optional[str]) -> Dict[str, Any]:
        """Return safe GitHub connection metadata without decrypting or returning the PAT."""
        if not session_token:
            return {"connected": False}
        record = await self._load_record(session_token)
        if not record:
            return {"connected": False}
        return {
            "connected": True,
            "login": record["login"],
            "name": record["name"],
            "avatar_url": record.get("avatar_url"),
            "scopes": record.get("scopes", []),
        }

    async def resolve_pat(self, session_token: Optional[str]) -> Optional[Tuple[str, str]]:
        """Backend-only resolver returning `(decrypted_pat, github_login)` for MCP calls."""
        if not session_token:
            return None
        record = await self._load_record(session_token)
        if not record:
            return None
        pat = self.decrypt_pat(record.get("encrypted_pat", ""))
        if not pat:
            return None
        return pat, str(record.get("login") or "")

    async def disconnect(self, session_token: Optional[str]) -> bool:
        """Delete the stored session connection from PostgreSQL and Redis immediately."""
        clean = (session_token or "").strip()
        if not clean:
            return False
        session_hash = _hash_session_token(clean)
        await self._delete_cached_record(session_hash)

        async with async_session_factory() as session:
            stmt = delete(GitHubConnection).where(GitHubConnection.session_key_hash == session_hash)
            res = await session.execute(stmt)
            await session.commit()
            return bool(res.rowcount)


github_session_store = GitHubSessionStore()
