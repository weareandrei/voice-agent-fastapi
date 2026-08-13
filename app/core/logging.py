import logging
import sys


def setup_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.addHandler(handler)
    root.setLevel(level)

    # Keep noisy libraries quieter unless debugging.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)


def redact_secret(value: str, *, keep_start: int = 6, keep_end: int = 4) -> str:
    if not value:
        return "<empty>"
    if len(value) <= keep_start + keep_end:
        return f"<set len={len(value)}>"
    return f"{value[:keep_start]}…{value[-keep_end:]} (len={len(value)})"
