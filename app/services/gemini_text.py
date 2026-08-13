from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
from typing import Any

from google import genai

from app.core.config import GEMINI_API_KEY, GEMINI_TEXT_MODEL
from app.core.logging import redact_secret

logger = logging.getLogger("gemini")


def get_client() -> genai.Client:
    if GEMINI_API_KEY:
        return genai.Client(api_key=GEMINI_API_KEY)
    return genai.Client()


def _prompt_contents(prompt: str, prior_context: str | None) -> str:
    if not prior_context:
        return prompt
    # Pipeline has no multi-turn Gemini session — inject prior memory into
    # each one-shot call so returning visitors get continuity.
    return (
        "You are a helpful voice agent continuing a conversation with a "
        "returning visitor. Use the prior context as a starting point; "
        "do not recite it unless useful. Stay natural and concise.\n\n"
        f"Prior conversation context:\n{prior_context}\n\n"
        f"User: {prompt}"
    )


async def stream_text_response(
    prompt: str,
    *,
    model: str | None = None,
    prior_context: str | None = None,
) -> AsyncIterator[str]:
    used_model = model or GEMINI_TEXT_MODEL
    contents = _prompt_contents(prompt, prior_context)
    if prior_context:
        logger.info("Gemini stream start with prior context")
    else:
        logger.info("Gemini stream start FRESH")

    client = get_client()
    try:
        stream = await client.aio.models.generate_content_stream(
            model=used_model,
            contents=contents,
        )
        token_count = 0
        async for chunk in stream:
            text = chunk.text
            if text:
                token_count += 1
                yield text
        logger.info("Gemini stream done tokens=%s", token_count)
    except Exception:
        logger.exception("Gemini stream failed model=%s", used_model)
        raise


SUMMARY_PROMPT = """You are summarizing a voice-agent conversation for later memory / soft-matching.

Given the transcript below, return ONLY valid JSON (no markdown fences) with this shape:
{{
  "summary_text": "2-4 sentence overview of what was discussed",
  "bullets": ["short bullet of an important point", "..."],
  "profile_facts": {{
    "optional_key": "stable fact about the user if clearly stated (name, interest, role, etc.)"
  }}
}}

Rules:
- Prefer concrete facts over fluff.
- If almost nothing happened, still return short honest summary_text and empty bullets/profile_facts.
- Do not invent details that are not in the transcript.

Transcript:
{transcript}
"""


def _format_transcript(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = (msg.get("role") or "unknown").upper()
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _parse_summary_json(raw: str) -> dict[str, Any]:
    text = raw.strip()
    # Tolerate accidental markdown fences.
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Summary JSON root must be an object")

    summary_text = str(data.get("summary_text") or "").strip()
    bullets_raw = data.get("bullets") or []
    if not isinstance(bullets_raw, list):
        bullets_raw = []
    bullets = [str(b).strip() for b in bullets_raw if str(b).strip()]

    profile_facts = data.get("profile_facts") or {}
    if not isinstance(profile_facts, dict):
        profile_facts = {}

    return {
        "summary_text": summary_text,
        "bullets": bullets,
        "profile_facts": profile_facts,
    }


# Summarize from our DB transcript — there is no durable Gemini chat session
# to query on disconnect (pipeline is one-shot per turn; Live session dies with WS).
def summarize_conversation(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
) -> dict[str, Any] | None:
    transcript = _format_transcript(messages)
    if not transcript.strip():
        logger.info("Skip summarize — empty transcript")
        return None

    used_model = model or GEMINI_TEXT_MODEL
    prompt = SUMMARY_PROMPT.format(transcript=transcript)
    logger.info(
        "Gemini summarize start model=%s messages=%s chars=%s key=%s",
        used_model,
        len(messages),
        len(transcript),
        redact_secret(GEMINI_API_KEY),
    )
    client = get_client()
    try:
        response = client.models.generate_content(
            model=used_model,
            contents=prompt,
        )
        raw = (response.text or "").strip()
        parsed = _parse_summary_json(raw)
        logger.info(
            "Gemini summarize done bullets=%s facts=%s",
            len(parsed["bullets"]),
            len(parsed["profile_facts"]),
        )
        return parsed
    except Exception:
        logger.exception("Gemini summarize failed model=%s", used_model)
        return None
