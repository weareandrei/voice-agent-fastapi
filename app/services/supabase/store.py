from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.services.supabase.clients import (
    ensure_continue_code,
    find_client_by_continue_code,
    get_or_create_client,
    link_cookie_to_client,
    normalize_continue_code,
)
from app.services.supabase.conversations import (
    add_message,
    complete_conversation,
    create_conversation,
    list_messages,
    save_summary,
)
from app.services.supabase.prior_context import get_prior_context_for_client

logger = logging.getLogger("supabase.store")


# Per-websocket session: client/conversation ids, memory, message sequence.
class ConversationStore:
    def __init__(self, *, mode: str) -> None:
        self.mode = mode
        self.client_id: str | None = None
        self.conversation_id: str | None = None
        self.cookie_id: str | None = None
        self.continue_code: str | None = None
        # Returning-visitor memory (from cookie_id → prior summary/transcript).
        self.continuing: bool = False
        self.prior_context: str | None = None
        self.prior_preview: str | None = None
        self.prior_source: str | None = None
        self._seq = 0

    def session_handshake(self) -> dict[str, Any]:
        return {
            "type": "session",
            "continuing": self.continuing,
            "client_id": self.client_id,
            "conversation_id": self.conversation_id,
            "prior_source": self.prior_source,
            "prior_preview": self.prior_preview,
            "continue_code": self.continue_code,
        }

    async def _load_prior_context(self, client_id: str) -> None:
        prior = await get_prior_context_for_client(client_id)
        if prior and prior.get("context"):
            self.continuing = True
            self.prior_context = prior["context"]
            self.prior_preview = prior.get("preview")
            self.prior_source = prior.get("source")
            logger.info(
                "session: returning visitor client=%s via %s preview=%r",
                client_id,
                self.prior_source,
                (self.prior_preview or "")[:120],
            )
        else:
            self.continuing = False
            self.prior_context = None
            self.prior_preview = None
            self.prior_source = None
            logger.info(
                "session: FRESH client=%s (no prior context)",
                client_id,
            )

    async def start(self, cookie_id: str | None) -> None:
        self.cookie_id = cookie_id or None
        logger.info(
            "session start mode=%s cookie_id=%s",
            self.mode,
            self.cookie_id,
        )
        client = await get_or_create_client(cookie_id=self.cookie_id)
        if not client:
            logger.info("session: no client row — memory disabled")
            return
        self.client_id = client["id"]
        self.continue_code = await ensure_continue_code(client)
        logger.info(
            "session: continue_code=%s client=%s — "
            "'To continue on another device, use code %s'",
            self.continue_code,
            self.client_id,
            self.continue_code,
        )

        await self._load_prior_context(self.client_id)

        conversation = await create_conversation(
            client_id=self.client_id,
            mode=self.mode,
        )
        if conversation:
            self.conversation_id = conversation["id"]

    # Cross-device: phone code → PC redeem → same client_id + prior context.
    async def redeem_continue_code(self, raw_code: str) -> dict[str, Any]:
        code = normalize_continue_code(raw_code)
        if len(code) < 4:
            logger.info("continue_code redeem rejected — invalid input %r", raw_code)
            return {"ok": False, "error": "Enter a valid continue code (4 digits)."}

        if not self.cookie_id:
            return {"ok": False, "error": "Missing browser cookie id."}

        if self.continue_code and code == self.continue_code:
            logger.info("continue_code redeem — already this client code=%s", code)
            return {
                "ok": True,
                "already": True,
                "message": "You're already on this continue code.",
            }

        try:
            target = await find_client_by_continue_code(code)
        except Exception:
            logger.exception("continue_code lookup failed code=%s", code)
            return {"ok": False, "error": "Could not look up continue code."}

        if not target:
            logger.info("continue_code redeem — not found code=%s", code)
            return {"ok": False, "error": "That continue code was not found."}

        previous_client_id = self.client_id
        linked = await link_cookie_to_client(
            target_client_id=target["id"],
            cookie_id=self.cookie_id,
            previous_client_id=previous_client_id,
            conversation_id=self.conversation_id,
        )
        if not linked:
            return {"ok": False, "error": "Failed to link continue code."}

        self.client_id = target["id"]
        self.continue_code = target.get("continue_code") or code
        await self._load_prior_context(self.client_id)

        logger.info(
            "continue_code REDEEMED code=%s → client=%s returning_visitor=%s",
            code,
            self.client_id,
            self.continuing,
        )
        return {
            "ok": True,
            "already": False,
            "message": (
                "Linked. Prior conversation loaded."
                if self.continuing
                else "Linked to that continue code."
            ),
        }

    async def save(self, role: str, content: str, **metadata: Any) -> None:
        if not self.client_id or not self.conversation_id:
            return
        self._seq += 1
        await add_message(
            conversation_id=self.conversation_id,
            client_id=self.client_id,
            role=role,
            content=content,
            sequence_no=self._seq,
            metadata=metadata or None,
        )

    # Complete conversation, then summarize from DB messages (no durable Gemini session).
    async def finish(self) -> None:
        if not self.conversation_id or not self.client_id:
            return

        await complete_conversation(self.conversation_id)

        # No turns exchanged — nothing useful to summarize.
        if self._seq <= 0:
            logger.info(
                "Skip summarize — no messages conv=%s", self.conversation_id
            )
            return

        from app.services.gemini_text import summarize_conversation

        messages = await list_messages(self.conversation_id)
        if not messages:
            logger.info(
                "Skip summarize — DB returned no messages conv=%s",
                self.conversation_id,
            )
            return

        # Blocking Gemini HTTP call; keep the event loop free.
        summary = await asyncio.to_thread(summarize_conversation, messages)
        if not summary:
            return

        await save_summary(
            conversation_id=self.conversation_id,
            client_id=self.client_id,
            summary_text=summary.get("summary_text"),
            bullets=summary.get("bullets"),
            profile_facts=summary.get("profile_facts"),
        )
