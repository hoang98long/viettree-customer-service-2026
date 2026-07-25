"""Redis implementation for cached RAG answers."""

import hashlib
import logging
import re
from typing import Optional

import redis

from app.config import Settings

logger = logging.getLogger(__name__)


class RedisAnswerCache:
    """Store answers by normalized query and degrade safely if Redis is down."""

    def __init__(self, settings: Settings) -> None:
        self.ttl_seconds = settings.rag_cache_ttl_seconds
        self.client: Optional[redis.Redis] = None
        try:
            self.client = redis.Redis.from_url(
                settings.redis_url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            self.client.ping()
            logger.info("Redis answer cache connected")
        except redis.RedisError as error:
            logger.warning("Redis unavailable; continuing without cache: %s", error)
            self.client = None

    @staticmethod
    def _key(query: str) -> str:
        normalized_query = re.sub(r"\s+", " ", query.strip()).casefold()
        digest = hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()
        return f"viettree:rag:answer:v1:{digest}"

    def get(self, query: str) -> Optional[str]:
        if not self.client:
            return None
        try:
            return self.client.get(self._key(query))
        except redis.RedisError as error:
            logger.warning("Redis cache read failed: %s", error)
            return None

    def set(self, query: str, answer: str) -> None:
        if not self.client:
            return
        try:
            self.client.setex(self._key(query), self.ttl_seconds, answer)
        except redis.RedisError as error:
            logger.warning("Redis cache write failed: %s", error)
