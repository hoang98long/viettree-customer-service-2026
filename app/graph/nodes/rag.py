import os
from functools import lru_cache
from typing import Any, Dict

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from app.config import get_settings

DB_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "db")
)


@lru_cache(maxsize=1)
def _get_retriever():
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")
    vectorstore = Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )
    # Smaller result sets mean less context for the LLM to process.
    k = get_settings().rag_retriever_k
    return vectorstore.as_retriever(search_kwargs={"k": k})


def rag_node(state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("query", "").strip()
    if not query:
        return state

    retrieved_docs = _get_retriever().invoke(query)
    return {
        **state,
        "query": query,
        "retrieved_docs": retrieved_docs,
    }
