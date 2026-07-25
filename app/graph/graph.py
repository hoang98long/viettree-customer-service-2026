from typing import List, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph import END, StateGraph

from .nodes.llm import llm_node
from .nodes.rag import rag_node


class AgentState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    use_rag: bool
    answer: str
    messages: List[BaseMessage]


def create_graph(always_retrieve: bool = False):
    """Create the assistant graph.

    ``always_retrieve`` is useful for a knowledge-base bot: it avoids a first
    LLM call merely to decide whether to search, reducing a RAG request from
    two LLM calls to one.
    """
    graph = StateGraph(AgentState)

    graph.add_node("llm", llm_node)
    graph.add_node("rag", rag_node)
    if always_retrieve:
        graph.set_entry_point("rag")
        graph.add_edge("rag", "llm")
        return graph.compile()

    graph.set_entry_point("llm")

    def decide_next(state: AgentState) -> str:
        if not state.get("query", "").strip():
            return END
        if state.get("answer"):
            return END
        if state.get("use_rag", False):
            return "rag"
        return "llm"

    graph.add_conditional_edges("llm", decide_next)
    graph.add_edge("rag", "llm")

    return graph.compile()
