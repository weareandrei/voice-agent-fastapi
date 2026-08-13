from __future__ import annotations

import base64
import logging

import httpx

from app.core.config import (
    ELEVENLABS_API_KEY,
    ELEVENLABS_MODEL_ID,
    ELEVENLABS_VOICE_ID,
)
from app.core.logging import redact_secret

logger = logging.getLogger("elevenlabs")


class ElevenLabsError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


async def synthesize_mp3(text: str) -> bytes:
    if not ELEVENLABS_API_KEY:
        logger.error("ELEVENLABS_API_KEY is missing")
        raise ElevenLabsError(
            "ELEVENLABS_API_KEY is missing. Add it to backend .env"
        )
    if not text.strip():
        return b""

    if not ELEVENLABS_VOICE_ID:
        logger.error("ELEVENLABS_VOICE_ID is empty")
        raise ElevenLabsError("ELEVENLABS_VOICE_ID is empty")

    url = (
        f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}/stream"
        f"?output_format=mp3_44100_128"
    )
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    body = {
        "text": text,
        "model_id": ELEVENLABS_MODEL_ID,
    }

    logger.info(
        "TTS request voice=%s model=%s text_len=%s key=%s",
        ELEVENLABS_VOICE_ID,
        ELEVENLABS_MODEL_ID,
        len(text),
        redact_secret(ELEVENLABS_API_KEY),
    )
    logger.debug("TTS text preview=%r", text[:120])

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode("utf-8", errors="replace")
                    logger.error(
                        "TTS failed status=%s voice=%s model=%s key=%s body=%s",
                        resp.status_code,
                        ELEVENLABS_VOICE_ID,
                        ELEVENLABS_MODEL_ID,
                        redact_secret(ELEVENLABS_API_KEY),
                        detail[:1000],
                    )
                    raise ElevenLabsError(
                        f"ElevenLabs {resp.status_code}: {detail[:500]}",
                        status_code=resp.status_code,
                        body=detail,
                    )

                parts: list[bytes] = []
                async for chunk in resp.aiter_bytes(chunk_size=4096):
                    if chunk:
                        parts.append(chunk)
                audio = b"".join(parts)
                logger.info(
                    "TTS ok status=%s bytes=%s for text_len=%s",
                    resp.status_code,
                    len(audio),
                    len(text),
                )
                return audio
    except ElevenLabsError:
        raise
    except httpx.HTTPError as exc:
        logger.exception("TTS network error: %s", exc)
        raise ElevenLabsError(f"ElevenLabs network error: {exc}") from exc


async def synthesize_mp3_base64(text: str) -> str:
    audio = await synthesize_mp3(text)
    return base64.b64encode(audio).decode("ascii")
