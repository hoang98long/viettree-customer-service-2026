"""Backward-compatible Telegram entry point.

Prefer running ``python demo.py --mode telegram``.
"""

from app.telegram import run_telegram_bot


if __name__ == "__main__":
    run_telegram_bot()
