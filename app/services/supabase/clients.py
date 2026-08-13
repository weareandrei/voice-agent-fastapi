from __future__ import annotations

import logging
import random
from typing import Any

from app.services.supabase.client import get_supabase
from app.services.supabase.db import insert, update

logger = logging.getLogger("supabase.clients")


def _generate_continue_code() -> str:
    return f"{random.randint(0, 9999):04d}"


async def find_client_by_continue_code(code: str) -> dict[str, Any] | None:
    db = await get_supabase()
    result = await (
        db.table("clients")
        .select("*")
        .eq("continue_code", code)
        .limit(1)
        .execute()
    )
    if not result.data:
        return None
    return result.data[0]


async def _clear_cookie_id(client_id: str) -> None:
    db = await get_supabase()
    await db.table("clients").update({"cookie_id": None}).eq("id", client_id).execute()


async def _assign_continue_code(client_id: str) -> str | None:
    for _ in range(12):
        code = _generate_continue_code()
        try:
            updated = await update("clients", client_id, {"continue_code": code})
            return updated.get("continue_code") or code
        except Exception:
            # Likely unique collision — try another code.
            logger.warning(
                "continue_code collision or update failed client=%s code=%s",
                client_id,
                code,
            )
            continue
    logger.error("Failed to assign continue_code for client=%s", client_id)
    return None


async def ensure_continue_code(client: dict[str, Any]) -> str | None:
    existing = (client.get("continue_code") or "").strip()
    if existing:
        return existing
    if not client.get("id"):
        return None
    code = await _assign_continue_code(client["id"])
    if code:
        client["continue_code"] = code
        logger.info("Assigned continue_code=%s client=%s", code, client["id"])
    return code


async def create_client(*, cookie_id: str | None = None) -> dict[str, Any] | None:
    code = _generate_continue_code()
    row = {
        "cookie_id": cookie_id,
        "continue_code": code,
    }
    try:
        created = await insert("clients", row)
        logger.info(
            "Created client id=%s cookie_id=%s continue_code=%s",
            created["id"],
            cookie_id,
            created.get("continue_code") or code,
        )
        return created
    except Exception:
        # Column may be missing or code collided — retry without code, then assign.
        logger.exception("Failed to create client with continue_code; retrying")
        row.pop("continue_code", None)
        try:
            created = await insert("clients", row)
            await ensure_continue_code(created)
            return created
        except Exception:
            logger.exception("Failed to create client")
            return None


async def _find_client_by_cookie(cookie_id: str) -> dict[str, Any] | None:
    db = await get_supabase()
    result = await (
        db.table("clients").select("*").eq("cookie_id", cookie_id).limit(1).execute()
    )
    if not result.data:
        return None
    return result.data[0]


async def get_or_create_client(
    *, cookie_id: str | None = None
) -> dict[str, Any] | None:
    if cookie_id:
        try:
            existing = await _find_client_by_cookie(cookie_id)
            if existing:
                await ensure_continue_code(existing)
                logger.info(
                    "Reused client id=%s cookie_id=%s continue_code=%s",
                    existing["id"],
                    cookie_id,
                    existing.get("continue_code"),
                )
                return existing
        except Exception:
            logger.exception("Failed looking up client by cookie_id=%s", cookie_id)

    return await create_client(cookie_id=cookie_id)


# Digits only from inputs like "4821" or "code 4821".
def normalize_continue_code(raw: str) -> str:
    digits = "".join(ch for ch in (raw or "") if ch.isdigit())
    return digits


# Remap this browser's cookie onto the target client; reassign the active conversation.
async def link_cookie_to_client(
    *,
    target_client_id: str,
    cookie_id: str,
    previous_client_id: str | None,
    conversation_id: str | None,
) -> dict[str, Any] | None:
    try:
        if previous_client_id and previous_client_id != target_client_id:
            await _clear_cookie_id(previous_client_id)
        updated = await update(
            "clients",
            target_client_id,
            {"cookie_id": cookie_id},
        )
        if conversation_id:
            db = await get_supabase()
            await (
                db.table("conversations")
                .update({"client_id": target_client_id})
                .eq("id", conversation_id)
                .execute()
            )
            await (
                db.table("messages")
                .update({"client_id": target_client_id})
                .eq("conversation_id", conversation_id)
                .execute()
            )
        logger.info(
            "Linked cookie_id=%s → client=%s (was %s) conv=%s",
            cookie_id,
            target_client_id,
            previous_client_id,
            conversation_id,
        )
        return updated
    except Exception:
        logger.exception(
            "Failed linking cookie_id=%s to client=%s", cookie_id, target_client_id
        )
        return None
