"""Application entry point for the VietTree assistant."""

import argparse
import logging

from app.services import RAGService
from app.telegram import run_telegram_bot


def run_console() -> None:
    """Run the RAG assistant in a local terminal."""
    rag_service = RAGService()
    console_chat_id = 0
    print("Welcome to VietTree AI Assistant Demo!")
    print("Enter your query or 'exit' to quit.")

    while True:
        query = input("Query: ").strip()
        if query.lower() == "exit":
            print("Goodbye!")
            return
        print(f"Answer: {rag_service.ask(console_chat_id, query)}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="VietTree customer-service assistant")
    parser.add_argument(
        "--mode",
        choices=("console", "telegram"),
        default="console",
        help="console: local terminal (default); telegram: start the Telegram bot",
    )
    args = parser.parse_args()
    logging.basicConfig(
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )

    if args.mode == "telegram":
        run_telegram_bot()
    else:
        run_console()


if __name__ == "__main__":
    main()
