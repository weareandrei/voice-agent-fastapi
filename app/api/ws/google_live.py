from __future__ import annotations

import asyncio
import base64
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types
from google.genai.live import AsyncSession

from app.api.ws.ws_util import handle_continue_code, parse_json_message, send_json
from app.core.config import GEMINI_API_KEY, GEMINI_LIVE_MODEL
from app.core.logging import redact_secret
from app.services.supabase import ConversationStore

logger = logging.getLogger("google_live")

googleLiveRouter = APIRouter()


def get_gemini_client() -> genai.Client:
    if GEMINI_API_KEY:
        return genai.Client(api_key=GEMINI_API_KEY)
    return genai.Client()


def build_live_system_instruction(
    prior_context: str | None,
    continue_code: str | None,
) -> str:
    if prior_context:
        text = (
            "You are a helpful voice agent continuing a conversation with a "
            "returning visitor. Use the prior context as a starting point; do "
            "not recite it unless useful. Keep replies concise for spoken audio.\n\n"
            f"Prior conversation context:\n{prior_context}"
        )
        if continue_code:
            text += (
                f"\n\nTheir continue code for other devices is {continue_code}."
            )
        logger.info(
            "Live: feeding prior context into system_instruction chars=%s",
            len(prior_context),
        )
        return text

    text = "You are a helpful voice agent. Keep replies concise for spoken audio."
    if continue_code:
        text += (
            f" If useful, you may tell the visitor: "
            f"'To continue on another device, use code {continue_code}'."
        )
    logger.info("Live: fresh system_instruction (no prior context)")
    return text


def extract_inline_audio(
    message: types.LiveServerMessage,
) -> list[tuple[bytes, str]]:
    chunks: list[tuple[bytes, str]] = []
    sc = message.server_content
    if not sc or not sc.model_turn or not sc.model_turn.parts:
        return chunks
    for part in sc.model_turn.parts:
        inline = part.inline_data
        if not inline or not inline.data:
            continue
        data = inline.data
        if isinstance(data, str):
            data = base64.b64decode(data)
        mime = inline.mime_type or "audio/pcm;rate=24000"
        chunks.append((data, mime))
    return chunks


def merge_transcript(existing: str, incoming: str) -> str:
    if not existing:
        return incoming
    if incoming == existing:
        return existing
    if incoming.startswith(existing):
        return incoming
    if existing.endswith(incoming):
        return existing
    return existing + incoming


async def forward_user_transcript(
    ws: WebSocket,
    conversation_store: ConversationStore,
    piece: str,
    final: bool,
    accumulated: str,
) -> str:
    merged = merge_transcript(accumulated, piece)
    logger.debug("User transcript final=%s text=%r", final, piece[:120])
    await send_json(
        ws,
        {"type": "transcript", "role": "user", "text": piece, "final": final},
    )
    if final and merged.strip():
        await conversation_store.save("user", merged.strip(), source="stt")
        return ""
    return merged


async def forward_assistant_transcript(
    ws: WebSocket,
    piece: str,
    final: bool,
    accumulated: str,
) -> str:
    merged = merge_transcript(accumulated, piece)
    logger.debug("Assistant transcript final=%s text=%r", final, piece[:120])
    await send_json(
        ws,
        {
            "type": "transcript",
            "role": "assistant",
            "text": piece,
            "final": final,
        },
    )
    return merged


async def forward_audio_chunks(
    ws: WebSocket,
    message: types.LiveServerMessage,
) -> None:
    for audio_bytes, mime in extract_inline_audio(message):
        logger.debug("Audio chunk bytes=%s mime=%s", len(audio_bytes), mime)
        await send_json(ws, {"type": "state", "value": "speaking"})
        await send_json(
            ws,
            {
                "type": "audio",
                "data": base64.b64encode(audio_bytes).decode("ascii"),
                "format": "pcm",
                "mime_type": mime,
                "sample_rate": 24000,
            },
        )


async def complete_live_turn(
    ws: WebSocket,
    conversation_store: ConversationStore,
    user_transcript: str,
    assistant_transcript: str,
) -> tuple[str, str]:
    if assistant_transcript.strip():
        await conversation_store.save(
            "assistant",
            assistant_transcript.strip(),
            source="live_tts_transcript",
        )
        assistant_transcript = ""
    if user_transcript.strip():
        await conversation_store.save("user", user_transcript.strip(), source="stt")
        user_transcript = ""
    logger.info("Live turn complete")
    await send_json(ws, {"type": "turn_complete"})
    await send_json(ws, {"type": "state", "value": "idle"})
    return user_transcript, assistant_transcript


async def forward_gemini_messages(
    session: AsyncSession,
    ws: WebSocket,
    stop: asyncio.Event,
    conversation_store: ConversationStore,
) -> None:
    user_transcript = ""
    assistant_transcript = ""

    while not stop.is_set():
        try:
            async for message in session.receive():
                if stop.is_set():
                    break

                sc = message.server_content
                if sc is None:
                    continue

                if sc.input_transcription and sc.input_transcription.text:
                    piece = sc.input_transcription.text
                    final = bool(getattr(sc.input_transcription, "finished", False))
                    user_transcript = await forward_user_transcript(
                        ws, conversation_store, piece, final, user_transcript
                    )

                if sc.output_transcription and sc.output_transcription.text:
                    piece = sc.output_transcription.text
                    final = bool(getattr(sc.output_transcription, "finished", False))
                    assistant_transcript = await forward_assistant_transcript(
                        ws, piece, final, assistant_transcript
                    )

                await forward_audio_chunks(ws, message)

                if sc.turn_complete:
                    user_transcript, assistant_transcript = await complete_live_turn(
                        ws,
                        conversation_store,
                        user_transcript,
                        assistant_transcript,
                    )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if stop.is_set():
                break
            # Gemini Live socket is dead (e.g. 1008 aborted). Do not retry receive —
            # that just spams the client with the same error forever.
            logger.exception("Live receive loop ended: %s", exc)
            try:
                await send_json(ws, {"type": "error", "message": str(exc)})
                await send_json(ws, {"type": "state", "value": "idle"})
            except Exception:  # noqa: BLE001
                pass
            break


async def seed_live_after_continue_link(
    session: AsyncSession,
    ws: WebSocket,
    prior_context: str | None,
) -> None:
    if not prior_context:
        return
    await send_json(ws, {"type": "state", "value": "thinking"})
    await session.send_client_content(
        turns=types.Content(
            role="user",
            parts=[
                types.Part(
                    text=(
                        "[System] Visitor just linked via continue code. "
                        "Welcome them back briefly using this prior context; "
                        "do not dump it verbatim.\n\n"
                        f"{prior_context}"
                    )
                )
            ],
        ),
        turn_complete=True,
    )


async def send_live_audio(
    session: AsyncSession,
    ws: WebSocket,
    payload: dict,
) -> None:
    await send_json(ws, {"type": "state", "value": "listening"})
    pcm = base64.b64decode(payload["data"])
    mime = payload.get("mime_type") or "audio/pcm;rate=16000"
    await session.send_realtime_input(audio=types.Blob(data=pcm, mime_type=mime))


async def send_live_text(
    session: AsyncSession,
    ws: WebSocket,
    text: str,
) -> None:
    logger.info("Live text turn len=%s preview=%r", len(text), text[:120])
    await send_json(ws, {"type": "state", "value": "thinking"})
    await session.send_client_content(
        turns=types.Content(
            role="user",
            parts=[types.Part(text=text)],
        ),
        turn_complete=True,
    )


# Google-only Gemini Live: audio in, audio out (+ transcripts).
@googleLiveRouter.websocket("/ws/google_live")
async def google_live_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    logger.info(
        "Google Live client connected model=%s gemini_key=%s",
        GEMINI_LIVE_MODEL,
        redact_secret(GEMINI_API_KEY),
    )

    conversation_store = ConversationStore(mode="google_live")
    await conversation_store.start(websocket.query_params.get("cookie_id"))
    await send_json(websocket, conversation_store.session_handshake())

    stop = asyncio.Event()
    forward_task: asyncio.Task | None = None

    try:
        if not GEMINI_LIVE_MODEL:
            raise ValueError(
                "GEMINI_LIVE_MODEL is empty. Set it in .env "
                "(e.g. gemini-3.1-flash-live-preview)."
            )

        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=types.Content(
                parts=[
                    types.Part(
                        text=build_live_system_instruction(
                            conversation_store.prior_context,
                            conversation_store.continue_code,
                        )
                    )
                ],
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
        )

        client = get_gemini_client()
        logger.info("Connecting Live with model=%r", GEMINI_LIVE_MODEL)
        async with client.aio.live.connect(
            model=GEMINI_LIVE_MODEL, config=config
        ) as session:
            await send_json(websocket, {"type": "state", "value": "ready"})
            forward_task = asyncio.create_task(
                forward_gemini_messages(
                    session, websocket, stop, conversation_store
                )
            )

            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break

                raw = message.get("text")
                if raw is None:
                    continue

                payload = parse_json_message(raw)
                if payload is None:
                    await send_json(
                        websocket,
                        {"type": "error", "message": "Invalid JSON payload"},
                    )
                    continue

                msg_type = payload.get("type")
                if msg_type == "continue_code":
                    result = await handle_continue_code(
                        websocket,
                        conversation_store,
                        str(payload.get("code") or ""),
                    )
                    if result.get("ok") and not result.get("already"):
                        await seed_live_after_continue_link(
                            session,
                            websocket,
                            conversation_store.prior_context,
                        )
                    continue

                if msg_type == "audio":
                    await send_live_audio(session, websocket, payload)
                    continue

                if msg_type == "audio_stream_end":
                    await session.send_realtime_input(audio_stream_end=True)
                    await send_json(
                        websocket, {"type": "state", "value": "thinking"}
                    )
                    continue

                if msg_type == "text":
                    text = (payload.get("text") or "").strip()
                    if text:
                        await conversation_store.save(
                            "user", text, source="typed"
                        )
                        await send_live_text(session, websocket, text)
                    continue

                if msg_type == "ping":
                    await send_json(websocket, {"type": "pong"})
                    continue

                logger.debug("Ignoring unknown message type=%s", msg_type)
    except WebSocketDisconnect:
        logger.info("Google Live client disconnected")
    except Exception as exc:  # noqa: BLE001
        logger.exception("Live websocket error: %s", exc)
        try:
            await send_json(websocket, {"type": "error", "message": str(exc)})
        except Exception:  # noqa: BLE001
            pass
    finally:
        stop.set()
        if forward_task is not None:
            forward_task.cancel()
            try:
                await forward_task
            except asyncio.CancelledError:
                pass
        # Live session dies with the socket; summarize from DB messages.
        await conversation_store.finish()
