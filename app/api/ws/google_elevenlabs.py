from __future__ import annotations

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.ws.ws_util import handle_continue_code, parse_json_message, send_json
from app.services.elevenlabs_tts import ElevenLabsError, synthesize_mp3_base64
from app.services.gemini_text import stream_text_response
from app.services.supabase import ConversationStore
from app.services.response_buffer import ResponseBuffer

logger = logging.getLogger("google_elevenlabs")

googleElevenlabsRouter = APIRouter()


async def speak(ws: WebSocket, phrases: list[str]) -> None:
    for phrase in phrases:
        logger.info("Speaking phrase_len=%s preview=%r", len(phrase), phrase[:80])
        await send_json(ws, {"type": "state", "value": "speaking"})
        audio_b64 = await synthesize_mp3_base64(phrase)
        if not audio_b64:
            logger.warning("Empty audio for phrase_len=%s", len(phrase))
            continue
        await send_json(
            ws,
            {"type": "audio", "data": audio_b64, "format": "mp3"},
        )


def _log_elevenlabs_error(exc: ElevenLabsError) -> None:
    logger.error(
        "ElevenLabs error status=%s body=%s",
        getattr(exc, "status_code", None),
        (getattr(exc, "body", None) or str(exc))[:1000],
    )


async def run_chat_turn(
    ws: WebSocket,
    text: str,
    prior_context: str | None,
) -> str:
    logger.info("Chat received text. Preview=%r", text[:120])
    await send_json(ws, {"type": "state", "value": "thinking"})

    response_buffer = ResponseBuffer()
    try:
        async for piece in stream_text_response(text, prior_context=prior_context):
            await send_json(ws, {"type": "token", "text": piece})
            
            speakable_phrases = response_buffer.push(piece)
            if not speakable_phrases:
                continue
            await speak(ws, speakable_phrases)

        leftover = response_buffer.flush()
        if leftover:
            await speak(ws, leftover)
    except ElevenLabsError as exc:
        _log_elevenlabs_error(exc)
        await send_json(ws, {"type": "error", "message": str(exc)})
    except Exception as exc:  # noqa: BLE001
        logger.error("Gemini error forwarded to client: %s", exc)
        await send_json(ws, {"type": "error", "message": str(exc)})

    await send_json(ws, {"type": "done"})
    await send_json(ws, {"type": "state", "value": "idle"})
    logger.info("Chat turn complete")
    return response_buffer.text


# Gemini text streaming + ElevenLabs TTS (response-buffered).
@googleElevenlabsRouter.websocket("/ws/google_elevenlabs")
async def google_elevenlabs_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    logger.info("Google ElevenLabs client connected")

    conversation_store = ConversationStore(mode="google_elevenlabs")
    await conversation_store.start(websocket.query_params.get("cookie_id"))
    await send_json(websocket, conversation_store.session_handshake())
    await send_json(websocket, {"type": "state", "value": "idle"})

    try:
        while True:
            raw = await websocket.receive_text()
            payload = parse_json_message(raw)
            if payload is None:
                await send_json(
                    websocket, {"type": "error", "message": "Invalid JSON payload"}
                )
                continue

            msg_type = payload.get("type")
            if msg_type == "continue_code":
                # Load prev conversation context and update handshake.
                await handle_continue_code(
                    websocket, conversation_store, str(payload.get("code") or "")
                )
                continue

            if msg_type == "chat":
                text = (payload.get("text") or "").strip()
                if text:
                    # Save user message and run chat turn.
                    await conversation_store.save("user", text)
                    reply = await run_chat_turn(
                        websocket,
                        text,
                        conversation_store.prior_context,
                    )
                    if reply:
                        await conversation_store.save("assistant", reply)
                continue

            logger.debug("Ignoring unknown message type=%s", msg_type)
    except WebSocketDisconnect:
        logger.info("Google ElevenLabs client disconnected")
    except Exception:
        logger.exception("Google ElevenLabs websocket crashed")
        raise
    finally:
        # Teardown: complete conversation + summarize from DB messages.
        await conversation_store.finish()
