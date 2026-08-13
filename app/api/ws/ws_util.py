from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import WebSocket

from app.services.supabase import ConversationStore

logger = logging.getLogger("ws")


async def send_json(ws: WebSocket, payload: dict[str, Any]) -> None:
    await ws.send_text(json.dumps(payload))


def parse_json_message(raw: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("Invalid JSON from client: %r", raw[:200])
        return None
    if not isinstance(data, dict):
        logger.warning("JSON payload is not an object: %r", raw[:200])
        return None
    return data


async def handle_continue_code(
    ws: WebSocket,
    conversation_store: ConversationStore,
    code: str,
) -> dict[str, Any]:
    logger.info("continue_code redeem attempt code=%r", code)
    result = await conversation_store.redeem_continue_code(code)
    await send_json(ws, conversation_store.session_handshake())
    if result.get("ok"):
        await send_json(
            ws,
            {
                "type": "continue_code_result",
                "ok": True,
                "message": result.get("message"),
                "continuing": conversation_store.continuing,
            },
        )
    else:
        await send_json(
            ws,
            {
                "type": "continue_code_result",
                "ok": False,
                "message": result.get("error") or "Redeem failed",
            },
        )
    return result
