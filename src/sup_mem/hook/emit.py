"""Dialect-aware hook I/O: stdin normalization + context injection for every host.

Ultra-light on purpose — imports only ``os``/``json``/``sys`` so the per-prompt hot path stays
import-clean (I2; the §11.2 subprocess test guards this). It must never pull in the ``clients``
package or anything heavier.

Claude Code and Codex inject raw stdout as context; Gemini honors only the
``hookSpecificOutput.additionalContext`` JSON envelope; Hermes reads ``{"context": ...}``. The
active host is read from ``SUP_MEM_CLIENT`` (absent → Claude Code, plain text — unchanged from
before multi-client).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

# Hermes platforms where the agent is talking to itself, not the user: a cron run or a
# delegate_task child. Injecting there spends tokens on nobody, and attributing them would fill
# the ledger with verdicts on prompts the user never wrote.
_HERMES_INTERNAL_PLATFORMS = frozenset({"cron", "subagent"})


def active_client() -> str:
    """The invoking host per ``SUP_MEM_CLIENT``, lower-cased; "" means Claude Code."""
    return os.environ.get("SUP_MEM_CLIENT", "").strip().lower()


def emit_context(text: str) -> None:
    if not text:
        return
    client = active_client()
    if client == "gemini":
        sys.stdout.write(json.dumps({"hookSpecificOutput": {"additionalContext": text}}) + "\n")
    elif client == "hermes":
        sys.stdout.write(json.dumps({"context": text}) + "\n")
    else:
        sys.stdout.write(text + "\n")


def _parts_text(value: Any) -> str:
    """A message as text: a plain string, or the text parts of a multimodal parts list."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            part["text"]
            for part in value
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def normalize_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Map a host's hook stdin onto the Claude Code field names the hooks read.

    Claude Code, Codex and Gemini already send ``prompt``/``session_id``/``transcript_path``.
    Hermes shell hooks send ``session_id`` at the top level and everything event-specific under
    ``extra`` (``user_message``, ``platform``, ``conversation_history``), so the prompt and the
    platform are lifted out here. Other hosts' payloads are returned untouched.
    """
    if active_client() != "hermes":
        return data
    extra = data.get("extra")
    extra = extra if isinstance(extra, dict) else {}
    out = dict(data)
    if not isinstance(out.get("prompt"), str):
        out["prompt"] = _parts_text(extra.get("user_message"))
    out["platform"] = str(extra.get("platform") or "")
    return out


def is_internal_turn(data: dict[str, Any]) -> bool:
    """True for host-internal turns (Hermes cron / subagent) that must neither inject nor log.
    Expects a payload already passed through ``normalize_payload``."""
    return active_client() == "hermes" and data.get("platform") in _HERMES_INTERNAL_PLATFORMS
