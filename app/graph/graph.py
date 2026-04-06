from typing import TypedDict, List
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langgraph.graph import StateGraph
from .nodes.llm import llm_node
from .nodes.rag import rag_node

class AgentState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    use_rag: bool
    answer: str
    messages: List[BaseMessage]

def create_graph():
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("llm", llm_node)
    graph.add_node("rag", rag_node)

    # Set entry point
    graph.set_entry_point("llm")

    # Define conditional function
    def decide_next(state: AgentState) -> str:
        if state.get("answer"):
            return "__end__"
        elif state.get("use_rag", False):
            return "rag"
        else:
            return "llm"  # fallback

    # Add conditional edges
    graph.add_conditional_edges("llm", decide_next)
    graph.add_edge("rag", "llm")

    # Compile the graph
    compiled_graph = graph.compile()
    return compiled_graph
