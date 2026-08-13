import os

from dotenv import load_dotenv

load_dotenv()


# Empty env values count as missing; strip accidental surrounding quotes.
def _env(name: str, default: str = "") -> str:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().strip("'\"").strip()


GEMINI_API_KEY = _env("GEMINI_API_KEY")
ELEVENLABS_API_KEY = _env("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = _env("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
ELEVENLABS_MODEL_ID = _env("ELEVENLABS_MODEL_ID", "eleven_flash_v2_5")

GEMINI_TEXT_MODEL = _env("GEMINI_TEXT_MODEL", "gemini-3.6-flash")
GEMINI_LIVE_MODEL = _env("GEMINI_LIVE_MODEL", "gemini-3.1-flash-live-preview")

SUPABASE_URL = _env("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = _env("SUPABASE_SERVICE_ROLE_KEY")
