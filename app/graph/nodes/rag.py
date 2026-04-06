import os
from typing import Dict, Any
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Define the RAG node function
def rag_node(state: Dict[str, Any]) -> Dict[str, Any]:
    # Extract query from state
    query = state.get("query", "")
    if not query:
        return state

    # Path to db directory
    db_path = os.path.join(os.path.dirname(__file__), "..", "..", "..", "db")

    # Initialize embeddings
    embeddings = OllamaEmbeddings(model="qwen3-embedding:0.6b")

    # Load vectorstore
    vectorstore = Chroma(persist_directory=db_path, embedding_function=embeddings)

    # Get retriever
    retriever = vectorstore.as_retriever()

    # Retrieve relevant documents
    retrieved_docs = retriever.invoke(query)

    # Update state with retrieved documents
    state["retrieved_docs"] = retrieved_docs

    return state
