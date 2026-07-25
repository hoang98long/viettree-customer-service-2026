"""Service API for asking the VietTree RAG assistant."""

import logging
from collections import defaultdict
from typing import DefaultDict, List

from langchain_core.messages import BaseMessage

from app.cache import RedisAnswerCache
from app.config import get_settings
from app.graph.graph import create_graph

logger = logging.getLogger(__name__)


class RAGService:
    """Coordinates RAG execution, conversation history, and answer caching."""

    def __init__(self) -> None:
        settings = get_settings()
        self.cache = RedisAnswerCache(settings)
        self.graph = create_graph(always_retrieve=True)
        self.chat_histories: DefaultDict[int, List[BaseMessage]] = defaultdict(list)

    def ask(self, chat_id: int, query: str) -> str:
        query = query.strip()
        if not query:
            return "Vui lòng gửi một câu hỏi."

        cached_answer = self.cache.get(query)
        if cached_answer:
            logger.info("RAG cache hit for chat %s", chat_id)
            return cached_answer

        result = self.graph.invoke(
            {
                "query": query,
                "retrieved_docs": [],
                "use_rag": False,
                "answer": "",
                "messages": self.chat_histories[chat_id].copy(),
            }
        )
        self.chat_histories[chat_id] = result.get(
            "messages", self.chat_histories[chat_id]
        )
        answer = result.get("answer", "Xin lỗi, tôi chưa tạo được câu trả lời.")
        self.cache.set(query, answer)
        return answer

    def clear_history(self, chat_id: int) -> None:
        self.chat_histories.pop(chat_id, None)
