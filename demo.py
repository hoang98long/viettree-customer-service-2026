from app.graph.graph import create_graph

def main():
    graph = create_graph()

    print("Welcome to VietTree AI Assistant Demo!")
    print("Enter your query or 'exit' to quit.")

    messages = []  # Maintain conversation history

    while True:
        query = input("Query: ").strip()
        if query.lower() == "exit":
            print("Goodbye!")
            break

        # Initial state
        initial_state = {
            "query": query,
            "retrieved_docs": [],
            "use_rag": False,
            "answer": "",
            "messages": messages.copy()  # Include history
        }

        # Run the graph
        result = graph.invoke(initial_state)

        # Update messages from result
        messages = result.get("messages", messages)

        # Print the answer
        answer = result.get("answer", "No answer generated.")
        print(f"Answer: {answer}\n")

if __name__ == "__main__":
    main()
