from __future__ import annotations

import asyncio
import logging

from supabase import AsyncClient, acreate_client

from app.core.config import SUPABASE_SERVICE_ROLE_KEY, SUPABASE_URL
from app.core.logging import redact_secret

logger = logging.getLogger("supabase")

_client: AsyncClient | None = None
_lock = asyncio.Lock()


async def get_supabase() -> AsyncClient:
    global _client
    if _client is not None:
        return _client

    async with _lock:
        if _client is not None:
            return _client

        if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
            raise RuntimeError(
                "Supabase is not configured. Set SUPABASE_URL and "
                "SUPABASE_SERVICE_ROLE_KEY in backend .env"
            )

        logger.info(
            "Creating async Supabase client url=%s key=%s",
            SUPABASE_URL,
            redact_secret(SUPABASE_SERVICE_ROLE_KEY),
        )
        _client = await acreate_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
        return _client
