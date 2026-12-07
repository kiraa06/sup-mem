"""Hermes Agent as a host: shell-hook payloads, the {"context"} dialect, payload-built turns,
the outcome loop end to end, and registration through the `hermes config` CLI.

Hermetic: every data dir is a tmp path and registration runs against a fake `hermes` runner,
so nothing touches the developer's real ~/.sup-mem or ~/.hermes.
"""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest

from sup_mem.clients import get_client
from sup_mem.clients.hermes import turns_from_messages
from sup_mem.config import Config, load_config
from sup_mem.hook import stop
from sup_mem.hook import user_prompt_submit as prompt_hook
from sup_mem.hook.emit import emit_context, is_internal_turn, normalize_payload
from sup_mem.mcp.server import MemoryTools
from sup_mem.registration import (
    HERMES_EVENTS,
    RegistrationError,
    command_executable,
    register_into_hermes,
)

SESSION = "20261207_101500_ab12cd"
MEMORY = "The staging deploy uses a blue-green strategy driven by the deploy.sh script."
PROMPT = "how does our staging deploy strategy use deploy.sh?"
ANSWER = "Staging runs blue-green: deploy.sh brings up the idle colour, then flips the strategy."


def _pre_llm_payload(prompt: Any, platform: str = "cli") -> dict[str, Any]:
    """The stdin Hermes sends a ``pre_llm_call`` shell hook (agent/shell_hooks.py)."""
    return {
        "hook_event_name": "pre_llm_call",
        "tool_name": None,
        "tool_input": None,
        "session_id": SESSION,
        "cwd": "/tmp",
        "profile": "default",
        "extra": {
            "user_message": prompt,
            "conversation_history": [],
            "is_first_turn": True,
            "model": "claude-opus",
            "platform": platform,
            "sender_id": "",
            "kanban_task_id": "",
        },
    }


def _post_llm_payload(history: list[dict[str, Any]], platform: str = "cli") -> dict[str, Any]:
    """The stdin Hermes sends a ``post_llm_call`` shell hook: the whole conversation, no path."""
    last_user = next(m["content"] for m in reversed(history) if m["role"] == "user")
    return {
        "hook_event_name": "post_llm_call",
        "tool_name": None,
        "tool_input": None,
        "session_id": SESSION,
        "cwd": "/tmp",
        "profile": "default",
        "extra": {
            "user_message": last_user,
            "assistant_response": history[-1]["content"],
            "conversation_history": history,
            "model": "claude-opus",
            "platform": platform,
            "kanban_task_id": "",
        },
    }


def _feed(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))


@pytest.fixture
def hermes_env(monkeypatch: pytest.MonkeyPatch, data_dir: Path) -> Path:
    monkeypatch.setenv("SUP_MEM_CLIENT", "hermes")
    monkeypatch.setenv("SUP_MEM_DATA_DIR", str(data_dir))
    return data_dir


def _remember(config: Config, text: str = MEMORY) -> None:
    tools = MemoryTools(config)
    try:
        tools.remember(text, tags=["deploy"])
    finally:
        tools.close()


def _stats(data_dir: Path) -> dict[str, int]:
    with sqlite3.connect(data_dir / "ledger.db") as conn:
        row = conn.execute(
            "SELECT SUM(injected), SUM(referenced), SUM(ignored), SUM(contradicted) FROM stats"
        ).fetchone()
    keys = ("injected", "referenced", "ignored", "contradicted")
    return {k: int(v or 0) for k, v in zip(keys, row, strict=True)}


# --- dialect + payload mapping ---------------------------------------------------------------
def test_emit_context_json_for_hermes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SUP_MEM_CLIENT", "hermes")
    emit_context("the postgres pool is capped at fifty")
    assert json.loads(capsys.readouterr().out) == {
        "context": "the postgres pool is capped at fifty"
    }


def test_normalize_lifts_prompt_and_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUP_MEM_CLIENT", "hermes")
    data = normalize_payload(_pre_llm_payload("why is the sqs queue backing up?"))
    assert data["prompt"] == "why is the sqs queue backing up?"
    assert data["platform"] == "cli"
    assert data["session_id"] == SESSION


def test_normalize_reads_multimodal_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUP_MEM_CLIENT", "hermes")
    parts = [
        {"type": "text", "text": "what is in this alarm screenshot?"},
        {"type": "image_url", "image_url": {"url": "data:..."}},
    ]
    assert normalize_payload(_pre_llm_payload(parts))["prompt"] == (
        "what is in this alarm screenshot?"
    )


def test_normalize_leaves_other_hosts_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUP_MEM_CLIENT", raising=False)
    claude = {"prompt": "hi", "session_id": "s", "transcript_path": "/t.jsonl"}
    assert normalize_payload(claude) is claude
    assert is_internal_turn({"platform": "cron"}) is False  # only Hermes has that notion


@pytest.mark.parametrize("platform", ["cron", "subagent"])
def test_internal_platforms_are_detected(monkeypatch: pytest.MonkeyPatch, platform: str) -> None:
    monkeypatch.setenv("SUP_MEM_CLIENT", "hermes")
    assert is_internal_turn(normalize_payload(_pre_llm_payload("x", platform))) is True
    assert is_internal_turn(normalize_payload(_pre_llm_payload("x", "telegram"))) is False


# --- turns from the payload ------------------------------------------------------------------
def test_turns_from_messages_keeps_only_real_text_turns() -> None:
    history = [
        {"role": "system", "content": "you are hermes"},
        {"role": "user", "content": "Summary of earlier work", "_compressed_summary": True},
        {"role": "user", "content": PROMPT},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},  # tool step only
        {"role": "tool", "content": "deploy.sh output", "tool_call_id": "t1"},
        {"role": "assistant", "content": [{"type": "text", "text": ANSWER}]},
    ]
    turns = turns_from_messages(history)
    assert [(t.role, t.kind) for t in turns] == [
        ("user", "summary"),
        ("user", ""),
        ("assistant", ""),
    ]
    assert turns[2].text == ANSWER
    assert [t.index for t in turns] == [0, 1, 2]
    assert all(t.ts == "" for t in turns)  # no host ts: see turns_from_messages docstring


def test_turns_from_payload_none_without_history() -> None:
    client = get_client("hermes")
    assert client.turns_from_payload({"extra": {"user_message": "hi"}}) is None
    assert client.turns_from_payload({}) is None
    assert get_client("claude").turns_from_payload({"extra": {"conversation_history": []}}) is None


# --- the outcome loop, end to end ------------------------------------------------------------
def test_hermes_loop_injects_logs_and_attributes(
    hermes_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = load_config()
    _remember(config)

    # pre_llm_call → JSON {"context"} carrying the memory, and a retrieval-log line.
    _feed(monkeypatch, _pre_llm_payload(PROMPT))
    assert prompt_hook.main() == 0
    injected = json.loads(capsys.readouterr().out)["context"]
    assert "blue-green" in injected and "auto-retrieved" in injected
    log = [json.loads(x) for x in (hermes_env / "retrieval.jsonl").read_text().splitlines()]
    assert log[-1]["session_id"] == SESSION and log[-1]["injected_ids"]

    # post_llm_call → the answer used the memory → referenced.
    history = [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": ANSWER}]
    _feed(monkeypatch, _post_llm_payload(history))
    assert stop.main() == 0
    assert capsys.readouterr().out == ""  # the stop hook never injects
    assert _stats(hermes_env) == {"injected": 1, "referenced": 1, "ignored": 0, "contradicted": 0}

    # Re-running the same post_llm_call adds nothing (cursor + dedupe).
    _feed(monkeypatch, _post_llm_payload(history))
    assert stop.main() == 0
    assert _stats(hermes_env)["injected"] == 1

    # The user's next prompt corrects it → contradicted, retroactively.
    history += [
        {"role": "user", "content": "no, that's outdated, staging moved to canary"},
        {"role": "assistant", "content": "Got it, canary it is."},
    ]
    _feed(monkeypatch, _post_llm_payload(history))
    assert stop.main() == 0
    assert _stats(hermes_env) == {"injected": 1, "referenced": 0, "ignored": 0, "contradicted": 1}


def test_hermes_loop_marks_unused_memory_ignored(
    hermes_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _remember(load_config())
    _feed(monkeypatch, _pre_llm_payload(PROMPT))
    prompt_hook.main()
    capsys.readouterr()
    history = [
        {"role": "user", "content": PROMPT},
        {"role": "assistant", "content": "Let me check the pipeline config first."},
    ]
    _feed(monkeypatch, _post_llm_payload(history))
    assert stop.main() == 0
    assert _stats(hermes_env) == {"injected": 1, "referenced": 0, "ignored": 1, "contradicted": 0}


def test_internal_turns_neither_inject_nor_log(
    hermes_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _remember(load_config())
    (hermes_env / "pinned.md").write_text("Kiran prefers short answers.", encoding="utf-8")
    _feed(monkeypatch, _pre_llm_payload(PROMPT, platform="subagent"))
    assert prompt_hook.main() == 0
    assert capsys.readouterr().out == ""
    assert not (hermes_env / "retrieval.jsonl").exists()

    history = [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": ANSWER}]
    _feed(monkeypatch, _post_llm_payload(history, platform="cron"))
    assert stop.main() == 0
    assert not (hermes_env / "ledger.db").exists()


def test_pinned_skip_clients(
    hermes_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (hermes_env / "pinned.md").write_text("Kiran prefers short answers.", encoding="utf-8")
    _feed(monkeypatch, _pre_llm_payload("thanks!"))
    prompt_hook.main()
    assert "Kiran prefers short answers." in json.loads(capsys.readouterr().out)["context"]

    monkeypatch.setenv("SUP_MEM_RETRIEVAL_PINNED_SKIP_CLIENTS", '["hermes"]')
    assert load_config().retrieval.pinned_skip_clients == ["hermes"]
    _feed(monkeypatch, _pre_llm_payload("thanks!"))
    prompt_hook.main()
    assert capsys.readouterr().out == ""  # trivial turn + no pinned → nothing at all


def test_pinned_skip_names_claude_explicitly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], data_dir: Path
) -> None:
    # No SUP_MEM_CLIENT means Claude Code; "claude" in the list must still match it.
    monkeypatch.setenv("SUP_MEM_DATA_DIR", str(data_dir))
    monkeypatch.setenv("SUP_MEM_RETRIEVAL_PINNED_SKIP_CLIENTS", '["claude"]')
    (data_dir / "pinned.md").write_text("Kiran prefers short answers.", encoding="utf-8")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"prompt": "thanks!"})))
    prompt_hook.main()
    assert capsys.readouterr().out == ""


def test_stop_without_history_or_transcript_is_a_noop(
    hermes_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _pre_llm_payload(PROMPT)  # a post_llm_call shape minus the conversation
    payload["hook_event_name"] = "post_llm_call"
    del payload["extra"]["conversation_history"]
    _feed(monkeypatch, payload)
    assert stop.main() == 0
    assert not (hermes_env / "ledger.db").exists()


def test_stop_survives_garbage(hermes_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("{not json"))
    assert stop.main() == 0
    _feed(monkeypatch, {"session_id": SESSION, "extra": {"conversation_history": "nope"}})
    assert stop.main() == 0


# --- registration through a fake `hermes` CLI ------------------------------------------------
class FakeHermes:
    """Stands in for `hermes config get --json` / `hermes config set` over an in-memory dict."""

    def __init__(self, store: dict[str, Any] | None = None, fail_get: bool = False) -> None:
        self.store: dict[str, Any] = store or {}
        self.sets: list[str] = []
        self.fail_get = fail_get

    def __call__(self, argv: list[str]) -> subprocess.CompletedProcess[str]:
        _, _, verb, key, *rest = argv
        if verb == "get":
            if self.fail_get:
                return subprocess.CompletedProcess(argv, 1, "", "boom: config.yaml is invalid")
            if key not in self.store:
                return subprocess.CompletedProcess(argv, 1, f"Config key not set: {key}\n", "")
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.store[key]), "")
        self.store[key] = json.loads(rest[0])
        self.sets.append(key)
        return subprocess.CompletedProcess(argv, 0, f"✓ Set {key}", "")


def _cmd(store: dict[str, Any], event: str) -> str:
    return next(
        e["command"]
        for e in store[f"hooks.{event}"]
        if "sup-mem" in command_executable(e["command"])
    )


def test_register_into_hermes_fresh(config: Config) -> None:
    fake = FakeHermes()
    report = register_into_hermes(config, hermes_bin="/usr/bin/hermes", run=fake)
    assert report["hooks_changed"] and report["mcp_changed"]
    for role, event in HERMES_EVENTS.items():
        (entry,) = fake.store[f"hooks.{event}"]
        assert entry["command"].startswith("env SUP_MEM_CLIENT=hermes ")
        assert command_executable(entry["command"]).endswith(
            {"user_prompt_submit": "sup-mem-hook-userprompt", "stop": "sup-mem-hook-stop"}[role]
        )
        assert entry["timeout"] in (10, 30)
    assert fake.store["mcp_servers.sup-mem"]["args"] == ["serve"]
    assert any("consent" in w for w in report["warnings"])


def test_register_into_hermes_is_idempotent_and_non_clobbering(config: Config) -> None:
    foreign = {"command": "/home/me/.hermes/agent-hooks/today.sh", "timeout": 5}
    fake = FakeHermes(
        {
            "hooks.pre_llm_call": [foreign],
            "mcp_servers.sup-mem": {"command": "/old/sup-mem", "args": ["serve"], "timeout": 90},
        }
    )
    register_into_hermes(config, hermes_bin="hermes", run=fake)
    assert fake.store["hooks.pre_llm_call"][0] == foreign  # the user's hook survives, first
    assert len(fake.store["hooks.pre_llm_call"]) == 2
    assert fake.store["mcp_servers.sup-mem"]["timeout"] == 90  # extra MCP keys survive

    fake.sets.clear()
    report = register_into_hermes(config, hermes_bin="hermes", run=fake)
    assert fake.sets == []  # second run writes nothing
    assert not report["hooks_changed"] and not report["mcp_changed"]
    assert len(fake.store["hooks.pre_llm_call"]) == 2


def test_register_into_hermes_dedupes_and_keeps_user_keys(config: Config) -> None:
    old = "env SUP_MEM_CLIENT=hermes /stale/venv/bin/sup-mem-hook-stop"
    fake = FakeHermes(
        {"hooks.post_llm_call": [{"command": old, "timeout": 30, "note": "mine"}, {"command": old}]}
    )
    register_into_hermes(config, hermes_bin="hermes", run=fake)
    (entry,) = fake.store["hooks.post_llm_call"]
    assert entry["note"] == "mine"
    assert "/stale/" not in entry["command"]  # a dead path is swapped for the resolved one


def test_register_into_hermes_refuses_bad_shapes_without_writing(config: Config) -> None:
    fake = FakeHermes({"hooks.post_llm_call": {"command": "oops, a mapping"}})
    with pytest.raises(RegistrationError, match="not a list"):
        register_into_hermes(config, hermes_bin="hermes", run=fake)
    assert fake.sets == []

    fake = FakeHermes(fail_get=True)
    with pytest.raises(RegistrationError, match="config get"):
        register_into_hermes(config, hermes_bin="hermes", run=fake)
    assert fake.sets == []


def test_register_into_hermes_needs_the_cli(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sup_mem.registration.shutil.which", lambda _name: None)
    with pytest.raises(RegistrationError, match="not on PATH"):
        register_into_hermes(config, run=FakeHermes())
