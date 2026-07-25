"""Telegram handlers and application factory."""

import asyncio
import logging

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from app.config import get_settings
from app.services import RAGService

logger = logging.getLogger(__name__)


def create_telegram_application() -> Application:
    """Build the Telegram application and register its handlers."""
    settings = get_settings()
    if not settings.telegram_bot_token:
        raise RuntimeError("Thiếu TELEGRAM_BOT_TOKEN. Hãy cấu hình trong file .env.")

    rag_service = RAGService()
    application = Application.builder().token(settings.telegram_bot_token).build()

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message:
            await update.message.reply_text(
                "Xin chào! Tôi là trợ lý VietTree. Hãy gửi câu hỏi để tôi tra cứu kho kiến thức."
            )

    async def clear(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.effective_chat and update.message:
            rag_service.clear_history(update.effective_chat.id)
            await update.message.reply_text("Đã xóa lịch sử hội thoại của cuộc trò chuyện này.")

    async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.message or not update.message.text or not update.effective_chat:
            return
        chat_id = update.effective_chat.id
        await update.effective_chat.send_action(ChatAction.TYPING)
        try:
            response = await asyncio.to_thread(rag_service.ask, chat_id, update.message.text)
            await update.message.reply_text(response)
        except Exception:
            logger.exception("RAG request failed for Telegram chat %s", chat_id)
            await update.message.reply_text(
                "Xin lỗi, hệ thống RAG hiện chưa phản hồi được. Hãy kiểm tra Ollama và thử lại."
            )

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("clear", clear))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, answer))
    return application


def run_telegram_bot() -> None:
    """Start Telegram polling."""
    logger.info("Telegram bot is starting")
    create_telegram_application().run_polling()
