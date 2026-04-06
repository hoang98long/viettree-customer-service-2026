from typing import Dict, Any
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# Define the LLM node function
def llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    query = state.get("query", "")
    retrieved_docs = state.get("retrieved_docs", [])
    messages = state.get("messages", [])

    llm = OllamaLLM(model="qwen2.5:7b")

    if not retrieved_docs:
        # Decide if to use RAG
        decision_prompt = PromptTemplate(
            input_variables=["query"],
            template="""
You are an assistant for VietTree AI products. Based on the user's query, decide if you need to retrieve additional information from the knowledge base to answer accurately.

Query: {query}

Answer only with 'yes' if you need retrieval, 'no' if you can answer directly.
"""
        )
        decision_chain = decision_prompt | llm
        decision = decision_chain.invoke({"query": query}).strip().lower()
        use_rag = decision == "yes"
        state["use_rag"] = use_rag

        if not use_rag:
            # Generate direct answer
            direct_prompt = PromptTemplate(
                input_variables=["query"],
                template="""
You are an assistant for VietTree AI products. Answer the user's query directly without additional retrieval.

Query: {query}

Answer:
"""
            )
            direct_chain = direct_prompt | llm
            answer = direct_chain.invoke({"query": query})
            state["answer"] = answer.strip()
            # Append to messages
            messages.append(HumanMessage(content=query))
            messages.append(AIMessage(content=answer.strip()))
            state["messages"] = messages
    else:
        # Generate answer based on retrieved docs
        context = "\n".join([doc.page_content for doc in retrieved_docs])
        answer_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template="""
You are an assistant for VietTree AI products. Use the provided context to answer the user's query accurately.

Context: {context}

Query: {query}

Answer:
"""
        )
        answer_chain = answer_prompt | llm
        answer = answer_chain.invoke({"query": query, "context": context})
        state["answer"] = answer.strip()
        # Append to messages
        messages.append(HumanMessage(content=query))
        messages.append(AIMessage(content=answer.strip()))
        state["messages"] = messages

    return state
