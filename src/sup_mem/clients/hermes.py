"""Hermes Agent adapter.

Hermes runs shell hooks for its plugin-hook events, so sup-mem plugs in with no Hermes plugin:

  * ``pre_llm_call``  → ``sup-mem-hook-userprompt`` (fires once per user turn; a stdout
    ``{"context": ...}`` is appended to that turn's user message, never the system prompt, so
    the prompt cache survives).
  * ``post_llm_call`` → ``sup-mem-hook-stop`` (fires once per completed turn).

Hermes' stdin is ``{hook_event_name, session_id, cwd, profile, extra}`` with the event fields
under ``extra`` — ``hook.emit.normalize_payload`` lifts the prompt out. There is no
``transcript_path``: ``post_llm_call`` pipes ``extra.conversation_history`` (OpenAI-format
messages) instead, so ``turns_from_payload`` builds the turns from it directly.

Config is Hermes' own ``config.yaml``, which only the ``hermes`` CLI should write, so
registration goes through ``hermes config get --json`` / ``hermes config set`` (see
``registration.register_into_hermes``). Hermes has no shell event before compaction, so the
PreCompact capture (PHASE10) and the SessionStart manifest are not wired for this host.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sup_mem.clients.base import (
    ClientAdapter,
    blocks_to_text,
    entry_role,
    entry_text,
    iter_jsonl_tail,
)
from sup_mem.registration import HERMES_EVENTS

if TYPE_CHECKING:
    from sup_mem.config import Config
    from sup_mem.ledger import Turn

# Marker Hermes puts on a compaction-summary message (agent/context_compressor.py). Such a row
# sits in the user role but is not the user reacting to a response.
_SUMMARY_KEY = "_compressed_summary"


def turns_from_messages(messages: list[Any]) -> list[Turn]:
    """Ordered user/assistant turns from OpenAI-format messages. Tool results, system rows and
    tool-call-only assistant steps (no text) are skipped.

    Timestamps are deliberately not carried: the ledger rejects a prompt match more than 120 s
    from the retrieval-log ts, and a host clock/zone mismatch there would turn every verdict
    into ``unknown``. Without ts a repeated prompt resolves to its latest occurrence."""
    from sup_mem.ledger import Turn

    turns: list[Turn] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = blocks_to_text(msg.get("content"))
        if not text.strip():
            continue
        kind = "summary" if role == "user" and msg.get(_SUMMARY_KEY) else ""
        turns.append(Turn(len(turns), str(role), text, kind=kind))
    return turns


class HermesClient(ClientAdapter):
    name = "hermes"
    events = HERMES_EVENTS
    dialect = "hermes"  # stdout JSON {"context": ...}

    def is_installed(self) -> bool:
        return (Path.home() / ".hermes").exists() or shutil.which("hermes") is not None

    def register(self, config: Config, **overrides: Any) -> dict[str, Any]:
        from sup_mem.registration import register_into_hermes

        return register_into_hermes(config, hermes_bin=overrides.get("hermes_bin"))

    def turns_from_payload(self, data: dict[str, Any]) -> list[Turn] | None:
        extra = data.get("extra")
        history = extra.get("conversation_history") if isinstance(extra, dict) else None
        if not isinstance(history, list):
            return None  # not a post_llm_call payload: fall back to transcript_path, if any
        return turns_from_messages(history)

    def parse_transcript(self, path: Path) -> list[Turn]:
        """A Hermes session JSONL export, read tolerantly (fail-open). Unused by the hooks —
        they get the conversation in the payload — but kept for tools that replay files."""
        from sup_mem.ledger import Turn

        turns: list[Turn] = []
        for entry in iter_jsonl_tail(path):
            role = entry_role(entry)
            if role not in ("user", "assistant"):
                continue
            text = entry_text(entry)
            if text.strip():
                kind = "summary" if role == "user" and entry.get(_SUMMARY_KEY) else ""
                turns.append(Turn(len(turns), role, text, kind=kind))
        return turns
