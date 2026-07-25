"""Centralized environment-based settings."""

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    telegram_bot_token: str
    redis_url: str
    rag_cache_ttl_seconds: int
    rag_retriever_k: int


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load environment variables once for the current process."""
    load_dotenv()
    return Settings(
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN", ""),
        redis_url=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        rag_cache_ttl_seconds=int(os.getenv("RAG_CACHE_TTL_SECONDS", "3600")),
        rag_retriever_k=int(os.getenv("RAG_RETRIEVER_K", "3")),
    )
