"""Unit and API tests for Phase 2 per-user encrypted GitHub PAT session vault."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from httpx import AsyncClient

from app.config import settings
from app.mcp import session_store as store_mod
from app.mcp.session_store import GitHubSessionStore, github_session_store
from app.rag.cache import redis_cache


class _InMemoryConnectionDB:
    """Minimal async SQLAlchemy session double supporting GitHubConnection CRUD."""

    def __init__(self) -> None:
        self.rows: dict[str, object] = {}

    @asynccontextmanager
    async def session_factory(self):
        db = self

        class _FakeResult:
            def __init__(self, row=None, rowcount: int = 0) -> None:
                self._row = row
                self.rowcount = rowcount

            def scalar_one_or_none(self):
                return self._row

        class _FakeSession:
            def add(self, obj) -> None:
                db.rows[obj.session_key_hash] = obj

            async def delete(self, obj) -> None:
                db.rows.pop(obj.session_key_hash, None)

            async def commit(self) -> None:
                return None

            async def execute(self, stmt):
                # Inspect bound literal parameter from SQLAlchemy WHERE clause
                params = stmt.compile().params
                target_hash = next(iter(params.values()), None)
                if stmt.is_delete:
                    existed = target_hash in db.rows
                    db.rows.pop(target_hash, None)
                    return _FakeResult(rowcount=1 if existed else 0)
                return _FakeResult(row=db.rows.get(target_hash))

        yield _FakeSession()


def test_fernet_encryption_never_stores_plaintext_and_handles_key_rotation(monkeypatch):
    monkeypatch.setattr(settings, "github_encryption_key", "test-passphrase-for-tark-studio")
    raw_pat = "ghp_very_secret_personal_access_token_12345"

    ciphertext = GitHubSessionStore.encrypt_pat(raw_pat)
    assert ciphertext != raw_pat
    assert raw_pat not in ciphertext
    assert GitHubSessionStore.decrypt_pat(ciphertext) == raw_pat

    # Key rotation must fail cleanly with None instead of raising InvalidToken.
    monkeypatch.setattr(settings, "github_encryption_key", "completely-different-key")
    assert GitHubSessionStore.decrypt_pat(ciphertext) is None


@pytest.mark.asyncio
async def test_github_pat_connect_status_isolation_and_disconnect(test_client: AsyncClient, monkeypatch):
    monkeypatch.setattr(settings, "github_encryption_key", "unit-test-key-32-chars-minimum")
    monkeypatch.setattr(settings, "github_mcp_enabled", True)
    monkeypatch.setattr(redis_cache, "get_client", AsyncMock(return_value=None))

    fake_db = _InMemoryConnectionDB()

    async def fake_verify_pat(pat: str):
        if pat == "ghp_alice_secret_token_999":
            return {"login": "alice", "name": "Alice", "avatar_url": "https://img/a", "scopes": ["repo"]}
        if pat == "ghp_bob_secret_token_888":
            return {"login": "bob", "name": "Bob", "avatar_url": "https://img/b", "scopes": ["read:user"]}
        raise PermissionError("GitHub PAT is invalid or expired (HTTP 401).")

    with patch.object(store_mod, "async_session_factory", fake_db.session_factory), \
         patch("app.api.integrations.github_mcp_host.verify_pat", side_effect=fake_verify_pat):

        # 1. Invalid PAT rejected with 401
        bad = await test_client.post("/api/v1/integrations/github/connect", json={"pat": "ghp_invalid_token_000"})
        assert bad.status_code == 401

        # 2. Disconnected caller gets connected=False
        empty_status = await test_client.get("/api/v1/integrations/github/status")
        assert empty_status.status_code == 200
        assert empty_status.json()["connected"] is False

        # 3. Alice connects her PAT -> encrypted at rest, raw PAT never echoed back
        resp_a = await test_client.post(
            "/api/v1/integrations/github/connect",
            json={"pat": "ghp_alice_secret_token_999"},
        )
        assert resp_a.status_code == 200
        body_a = resp_a.json()
        assert body_a["connected"] is True
        assert body_a["login"] == "alice"
        assert body_a["scopes"] == ["repo"]
        assert "ghp_alice_secret_token_999" not in resp_a.text
        tok_a = body_a["session_token"]
        assert tok_a and "tark_gh_session" in resp_a.cookies

        # 4. Separate anonymous browser (no cookie) connects Bob's PAT -> isolated session
        test_client.cookies.clear()
        resp_b = await test_client.post(
            "/api/v1/integrations/github/connect",
            json={"pat": "ghp_bob_secret_token_888"},
        )
        assert resp_b.status_code == 200
        tok_b = resp_b.json()["session_token"]
        assert tok_b != tok_a

        # Verify DB holds ciphertext only (no plaintext PAT or raw session token)
        assert len(fake_db.rows) == 2
        for stored_hash, row in fake_db.rows.items():
            assert stored_hash not in (tok_a, tok_b)
            assert "ghp_" not in row.encrypted_pat

        # 5. Status & backend-only PAT resolver strictly isolate Alice vs Bob (clear cookie so headers govern)
        test_client.cookies.clear()
        status_a = await test_client.get("/api/v1/integrations/github/status", headers={"X-GitHub-Session": tok_a})
        assert status_a.json()["login"] == "alice"
        status_b = await test_client.get("/api/v1/integrations/github/status", headers={"X-GitHub-Session": tok_b})
        assert status_b.json()["login"] == "bob"

        assert await github_session_store.resolve_pat(tok_a) == ("ghp_alice_secret_token_999", "alice")
        assert await github_session_store.resolve_pat(tok_b) == ("ghp_bob_secret_token_888", "bob")

        # 6. Disconnect Alice -> Alice wiped, Bob unaffected
        del_a = await test_client.delete("/api/v1/integrations/github", headers={"X-GitHub-Session": tok_a})
        assert del_a.status_code == 200
        assert del_a.json()["disconnected"] is True

        status_a_after = await test_client.get("/api/v1/integrations/github/status", headers={"X-GitHub-Session": tok_a})
        assert status_a_after.json()["connected"] is False
        assert await github_session_store.resolve_pat(tok_a) is None
        assert await github_session_store.resolve_pat(tok_b) == ("ghp_bob_secret_token_888", "bob")
