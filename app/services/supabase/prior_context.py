from __future__ import annotations

import logging
from typing import Any

from app.services.supabase.conversations import (
    latest_completed_conversation_id,
    latest_summary_for_client,
    list_messages,
)

logger = logging.getLogger("supabase.prior_context")


def format_summary_as_context(summary: dict[str, Any]) -> str:
    parts: list[str] = []
    text = (summary.get("summary_text") or "").strip()
    if text:
        parts.append(text)
    bullets = summary.get("bullets") or []
    if bullets:
        parts.append("Key points:")
        parts.extend(f"- {b}" for b in bullets if str(b).strip())
    facts = summary.get("profile_facts") or {}
    if isinstance(facts, dict) and facts:
        parts.append("Known facts:")
        for key, value in facts.items():
            parts.append(f"- {key}: {value}")
    return "\n".join(parts).strip()


def format_messages_as_context(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = (msg.get("role") or "unknown").upper()
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines).strip()


# Prefer latest summary; fall back to last completed conversation transcript.
async def get_prior_context_for_client(client_id: str) -> dict[str, Any] | None:
    try:
        summary = await latest_summary_for_client(client_id)
        if summary:
            context = format_summary_as_context(summary)
            if context:
                logger.info(
                    "prior_context: found summary id=%s conv=%s chars=%s client=%s",
                    summary.get("id"),
                    summary.get("conversation_id"),
                    len(context),
                    client_id,
                )
                return {
                    "source": "summary",
                    "conversation_id": summary.get("conversation_id"),
                    "preview": (summary.get("summary_text") or context)[:240],
                    "context": context,
                }

        prior_conv_id = await latest_completed_conversation_id(client_id)
        if not prior_conv_id:
            logger.info(
                "prior_context: no prior conversation for client=%s", client_id
            )
            return None

        messages = await list_messages(prior_conv_id)
        context = format_messages_as_context(messages)
        if not context:
            logger.info(
                "prior_context: prior conv=%s has no messages client=%s",
                prior_conv_id,
                client_id,
            )
            return None

        logger.info(
            "prior_context: fallback transcript conv=%s messages=%s chars=%s client=%s",
            prior_conv_id,
            len(messages),
            len(context),
            client_id,
        )
        return {
            "source": "messages",
            "conversation_id": prior_conv_id,
            "preview": context[:240],
            "context": context,
        }
    except Exception:
        logger.exception("prior_context: lookup failed client=%s", client_id)
        return None
