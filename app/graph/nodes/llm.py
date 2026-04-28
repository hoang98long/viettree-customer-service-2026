from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_ollama import OllamaLLM

LLM = OllamaLLM(model="qwen2.5:7b")

DECISION_CHAIN = PromptTemplate(
    input_variables=["query"],
    template="""
You are an assistant for VietTree AI products. Based on the user's query, decide if you need to retrieve additional information from the knowledge base to answer accurately.

Query: {query}

Answer only with 'yes' if you need retrieval, 'no' if you can answer directly.
""",
) | LLM

DIRECT_ANSWER_CHAIN = PromptTemplate(
    input_variables=["query"],
    template="""
You are an assistant for VietTree AI products. Answer the user's query directly without additional retrieval.

Query: {query}

Answer:
""",
) | LLM

RAG_ANSWER_CHAIN = PromptTemplate(
    input_variables=["query", "context"],
    template="""
You are an assistant for VietTree AI products. Use the provided context to answer the user's query accurately.

Context: {context}

Query: {query}

Answer:
""",
) | LLM


def _build_messages(messages: List[BaseMessage], query: str, answer: str) -> List[BaseMessage]:
    return [*messages, HumanMessage(content=query), AIMessage(content=answer)]


def llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("query", "").strip()
    if not query:
        return state

    retrieved_docs = state.get("retrieved_docs", [])
    messages = state.get("messages", [])

    if not retrieved_docs:
        if state.get("use_rag", False):
            answer = DIRECT_ANSWER_CHAIN.invoke({"query": query}).strip()
            return {
                **state,
                "query": query,
                "use_rag": False,
                "answer": answer,
                "messages": _build_messages(messages, query, answer),
            }

        use_rag = DECISION_CHAIN.invoke({"query": query}).strip().lower() == "yes"
        if use_rag:
            return {**state, "query": query, "use_rag": True}

        answer = DIRECT_ANSWER_CHAIN.invoke({"query": query}).strip()
        return {
            **state,
            "query": query,
            "use_rag": False,
            "answer": answer,
            "messages": _build_messages(messages, query, answer),
        }

    context = "\n\n".join(
        doc.page_content.strip()
        for doc in retrieved_docs
        if isinstance(doc, Document) and doc.page_content.strip()
    )
    answer = RAG_ANSWER_CHAIN.invoke({"query": query, "context": context}).strip()
    return {
        **state,
        "query": query,
        "answer": answer,
        "messages": _build_messages(messages, query, answer),
    }
