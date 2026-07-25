"""Telegram entry point for the VietTree RAG assistant.

Run with: python telegram_bot.py
"""

import asyncio
import logging
import os
from collections import defaultdict

from dotenv import load_dotenv
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from app.graph.graph import create_graph


load_dotenv()
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# A separate LangGraph session history is retained for every Telegram chat.
chat_histories = defaultdict(list)
graph = create_graph()


def ask_rag(chat_id: int, query: str) -> str:
    """Invoke the existing RAG graph and save the resulting chat history."""
    result = graph.invoke(
        {
            "query": query,
            "retrieved_docs": [],
            "use_rag": False,
            "answer": "",
            "messages": chat_histories[chat_id].copy(),
        }
    )
    chat_histories[chat_id] = result.get("messages", chat_histories[chat_id])
    return result.get("answer", "Xin lỗi, tôi chưa tạo được câu trả lời.")


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "Xin chào! Tôi là trợ lý VietTree. Hãy gửi câu hỏi, tôi sẽ tra cứu kho kiến thức khi cần."
    )


async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Đã xóa lịch sử hội thoại của cuộc trò chuyện này.")


async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    chat_id = update.effective_chat.id
    await update.effective_chat.send_action(ChatAction.TYPING)
    try:
        # Ollama/LangGraph is synchronous, so keep Telegram's event loop responsive.
        response = await asyncio.to_thread(ask_rag, chat_id, update.message.text.strip())
        await update.message.reply_text(response)
    except Exception:
        logger.exception("RAG request failed for Telegram chat %s", chat_id)
        await update.message.reply_text(
            "Xin lỗi, hệ thống RAG hiện chưa phản hồi được. Hãy kiểm tra Ollama và thử lại."
        )


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("Thiếu TELEGRAM_BOT_TOKEN. Hãy cấu hình trong file .env.")

    application = Application.builder().token(token).build()
    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("clear", clear))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, answer))
    logger.info("Telegram bot is starting")
    application.run_polling()


if __name__ == "__main__":
    main()
