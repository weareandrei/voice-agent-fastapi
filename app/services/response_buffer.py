import re


# Accumulates the full Gemini reply while yielding speakable chunks for TTS.
class ResponseBuffer:
    def __init__(self, max_chars: int = 120) -> None:
        self._reply = ""
        self._pending = ""
        self._max_chars = max_chars

    @property
    def text(self) -> str:
        return self._reply.strip()

    def push(self, token: str) -> list[str]:
        if not token:
            return []
        self._reply += token
        self._pending += token
        return self._extract(force=False)

    def flush(self) -> list[str]:
        return self._extract(force=True)

    def _extract(self, *, force: bool) -> list[str]:
        out: list[str] = []
        while True:
            match = re.search(r"[.!?…](?:[\"'\)]*)(?:\s+|$)", self._pending)
            if match:
                end = match.end()
                sentence = self._pending[:end].strip()
                self._pending = self._pending[end:]
                if sentence:
                    out.append(sentence)
                continue

            if force and self._pending.strip():
                out.append(self._pending.strip())
                self._pending = ""
            elif not force and len(self._pending) >= self._max_chars:
                split_at = self._pending.rfind(" ")
                if split_at <= 0:
                    split_at = len(self._pending)
                chunk = self._pending[:split_at].strip()
                self._pending = self._pending[split_at:].lstrip()
                if chunk:
                    out.append(chunk)
                continue
            break
        return out
