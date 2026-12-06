"""Application configuration using Pydantic Settings."""

from pathlib import Path
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ENV_FILE = Path(__file__).resolve().parent.parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(_ENV_FILE, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application settings
    app_env: str = Field(default="development", alias="APP_ENV")
    debug: bool = Field(default=True, alias="DEBUG")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    # PostgreSQL & pgvector settings
    postgres_user: str = Field(default="postgres", alias="POSTGRES_USER")
    postgres_password: str = Field(default="postgres", alias="POSTGRES_PASSWORD")
    postgres_host: str = Field(default="localhost", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5433, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="tark_studio", alias="POSTGRES_DB")

    # Explicit Database URL override (supports external or container databases)
    database_url: Optional[str] = Field(default=None, alias="DATABASE_URL")

    # External AI Provider settings
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    ollama_num_ctx: int = Field(default=8192, alias="OLLAMA_NUM_CTX")
    ollama_num_gpu: int = Field(default=99, alias="OLLAMA_NUM_GPU")
    ollama_keep_alive: str = Field(default="60m", alias="OLLAMA_KEEP_ALIVE")
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    gemini_api_key: Optional[str] = Field(default=None, alias="GEMINI_API_KEY")

    # Embedding Provider settings (ollama [local], cloudflare [production])
    embedding_provider: str = Field(default="ollama", alias="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="nomic-embed-text", alias="EMBEDDING_MODEL")

    # Cloudflare Workers AI settings (for independent cloud production embeddings)
    cloudflare_account_id: Optional[str] = Field(default=None, alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token: Optional[str] = Field(default=None, alias="CLOUDFLARE_API_TOKEN")
    cloudflare_embedding_model: str = Field(
        default="@cf/baai/bge-base-en-v1.5", alias="CLOUDFLARE_EMBEDDING_MODEL"
    )
    cloudflare_vision_model: str = Field(
        default="@cf/meta/llama-3.2-11b-vision-instruct", alias="CLOUDFLARE_VISION_MODEL"
    )
    enable_vision_ocr: bool = Field(default=True, alias="ENABLE_VISION_OCR")

    # Reranker settings (baseline, onnx)
    reranker_type: str = Field(default="onnx", alias="RERANKER_TYPE")
    reranker_model_onnx: str = Field(default="Xenova/ms-marco-MiniLM-L-6-v2", alias="RERANKER_MODEL_ONNX")
    reranker_top_k: int = Field(default=7, alias="RERANKER_TOP_K")
    reranker_candidate_k: int = Field(default=20, alias="RERANKER_CANDIDATE_K")

    # Conversation Memory settings (Rolling summary + Token-budget buffer)
    memory_token_budget: int = Field(default=2048, alias="MEMORY_TOKEN_BUDGET")
    memory_summary_threshold_tokens: int = Field(default=1024, alias="MEMORY_SUMMARY_THRESHOLD_TOKENS")
    memory_summary_min_messages: int = Field(default=4, alias="MEMORY_SUMMARY_MIN_MESSAGES")
    memory_summary_max_tokens: int = Field(default=250, alias="MEMORY_SUMMARY_MAX_TOKENS")

    # Security & CORS settings
    cors_origins: str = Field(default="http://localhost:5173,http://localhost:3000", alias="CORS_ORIGINS")

    # Redis Cache & Distributed Rate Limiting (fail-open when disabled or unreachable)
    redis_enabled: bool = Field(default=False, alias="REDIS_ENABLED")
    redis_url: Optional[str] = Field(default=None, alias="REDIS_URL")
    cache_ttl_seconds: int = Field(default=86400, alias="CACHE_TTL_SECONDS")
    embedding_cache_ttl_seconds: int = Field(default=604800, alias="EMBEDDING_CACHE_TTL_SECONDS")
    semantic_cache_enabled: bool = Field(default=True, alias="SEMANTIC_CACHE_ENABLED")
    semantic_cache_threshold: float = Field(default=0.90, alias="SEMANTIC_CACHE_THRESHOLD")
    semantic_cache_max_entries: int = Field(default=100, alias="SEMANTIC_CACHE_MAX_ENTRIES")

    # Agentic Web Search & Intent Router (Cloud mode only, strictly blocked in Local Sovereign mode)
    tavily_api_key: Optional[str] = Field(default=None, alias="TAVILY_API_KEY")
    web_search_enabled: bool = Field(default=True, alias="WEB_SEARCH_ENABLED")
    web_search_max_results: int = Field(default=5, alias="WEB_SEARCH_MAX_RESULTS")
    web_search_timeout_sec: float = Field(default=5.0, alias="WEB_SEARCH_TIMEOUT_SEC")
    web_search_cache_ttl_seconds: int = Field(default=900, alias="WEB_SEARCH_CACHE_TTL_SECONDS")
    intent_router_model: str = Field(default="qwen/qwen3.8-27b", alias="INTENT_ROUTER_MODEL")

    # GitHub MCP Integration (Per-User Encrypted PAT Vault)
    github_mcp_enabled: bool = Field(default=True, alias="GITHUB_MCP_ENABLED")
    github_encryption_key: Optional[str] = Field(default=None, alias="GITHUB_ENCRYPTION_KEY")

    @property
    def allowed_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins or allow all in debug mode."""
        if self.debug:
            return ["*"]
        if not self.cors_origins:
            return ["http://localhost:5173", "http://localhost:3000"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def async_database_url(self) -> str:
        """Resolve async SQLAlchemy database connection string."""
        if self.database_url:
            url = self.database_url
            if url.startswith("postgresql://"):
                url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
            # asyncpg requires 'ssl=' instead of 'sslmode=', and does not accept 'channel_binding'
            if "sslmode=" in url:
                url = url.replace("sslmode=", "ssl=")
            if "channel_binding=" in url:
                import re
                url = re.sub(r"[?&]channel_binding=[^&]+", "", url)
                if "?" not in url and "&" in url:
                    url = url.replace("&", "?", 1)
            return url
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}@"
            f"{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
