from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI

from app.api.ws.google_live import googleLiveRouter
from app.api.ws.google_elevenlabs import googleElevenlabsRouter
from app.core.config import (
    ELEVENLABS_API_KEY,
    ELEVENLABS_MODEL_ID,
    ELEVENLABS_VOICE_ID,
    GEMINI_API_KEY,
    GEMINI_LIVE_MODEL,
    GEMINI_TEXT_MODEL,
    SUPABASE_SERVICE_ROLE_KEY,
    SUPABASE_URL,
)
from app.core.logging import setup_logging

setup_logging()

import logging

logger = logging.getLogger("app")

app = FastAPI(title="Voice Agent")
app.include_router(googleElevenlabsRouter)
app.include_router(googleLiveRouter)

@app.on_event("startup")
async def log_startup_config() -> None:
    required = {
        "GEMINI_API_KEY": GEMINI_API_KEY,
        "GEMINI_TEXT_MODEL": GEMINI_TEXT_MODEL,
        "GEMINI_LIVE_MODEL": GEMINI_LIVE_MODEL,
        "ELEVENLABS_API_KEY": ELEVENLABS_API_KEY,
        "ELEVENLABS_VOICE_ID": ELEVENLABS_VOICE_ID,
        "ELEVENLABS_MODEL_ID": ELEVENLABS_MODEL_ID,
        "SUPABASE_URL": SUPABASE_URL,
        "SUPABASE_SERVICE_ROLE_KEY": SUPABASE_SERVICE_ROLE_KEY,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        logger.warning(
            "Backend starting — missing required config: %s",
            ", ".join(missing),
        )
    else:
        logger.info("Backend starting — all required config present")
