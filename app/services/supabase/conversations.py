from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from app.services.supabase.client import get_supabase
from app.services.supabase.db import insert, update

logger = logging.getLogger("supabase.conversations")


async def create_conversation(
    *,
    client_id: str,
    mode: str,
) -> dict[str, Any] | None:
    row = {
        "client_id": client_id,
        "mode": mode,
        "status": "active",
    }
    try:
        created = await insert("conversations", row)
        logger.info(
            "Created conversation id=%s client=%s mode=%s",
            created["id"],
            client_id,
            mode,
        )
        return created
    except Exception:
        logger.exception("Failed to create conversation")
        return None


async def add_message(
    *,
    conversation_id: str,
    client_id: str,
    role: str,
    content: str,
    sequence_no: int,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if not content.strip():
        return None

    row = {
        "conversation_id": conversation_id,
        "client_id": client_id,
        "role": role,
        "content": content,
        "sequence_no": sequence_no,
        "metadata": metadata or {},
    }
    try:
        created = await insert("messages", row)
        logger.info(
            "Saved message seq=%s role=%s conv=%s len=%s",
            sequence_no,
            role,
            conversation_id,
            len(content),
        )
        return created
    except Exception:
        logger.exception("Failed to save message seq=%s", sequence_no)
        return None


async def complete_conversation(conversation_id: str) -> None:
    try:
        await update(
            "conversations",
            conversation_id,
            {
                "status": "completed",
                "ended_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        logger.info("Completed conversation id=%s", conversation_id)
    except Exception:
        logger.exception("Failed to complete conversation id=%s", conversation_id)


async def list_messages(conversation_id: str) -> list[dict[str, Any]]:
    try:
        db = await get_supabase()
        result = await (
            db.table("messages")
            .select("role,content,sequence_no")
            .eq("conversation_id", conversation_id)
            .order("sequence_no")
            .execute()
        )
        return list(result.data or [])
    except Exception:
        logger.exception("Failed listing messages for conv=%s", conversation_id)
        return []


async def save_summary(
    *,
    conversation_id: str,
    client_id: str,
    summary_text: str | None,
    bullets: list[str] | None = None,
    profile_facts: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    row = {
        "conversation_id": conversation_id,
        "client_id": client_id,
        "summary_text": summary_text,
        "bullets": bullets or [],
        "profile_facts": profile_facts or {},
    }
    try:
        created = await insert("summaries", row)
        logger.info(
            "Saved summary conv=%s bullets=%s",
            conversation_id,
            len(row["bullets"]),
        )
        return created
    except Exception:
        logger.exception("Failed to save summary for conv=%s", conversation_id)
        return None


async def latest_summary_for_client(client_id: str) -> dict[str, Any] | None:
    db = await get_supabase()
    result = await (
        db.table("summaries")
        .select("id,conversation_id,summary_text,bullets,profile_facts,created_at")
        .eq("client_id", client_id)
        .order("created_at", desc=True)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    return result.data[0]


async def latest_completed_conversation_id(client_id: str) -> str | None:
    db = await get_supabase()
    result = await (
        db.table("conversations")
        .select("id")
        .eq("client_id", client_id)
        .eq("status", "completed")
        .order("ended_at", desc=True)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    return result.data[0]["id"]
