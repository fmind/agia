"""Unit tests for AGIA stdlib argparse CLI."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from agia.cli.main import (
    _resolve_server_bind,
    _run_benchmark_script,
    build_config_from_args,
    build_parser,
    load_env_file,
    main,
)
from agia.config import AgiaConfig
from agia.engine import AgiaGuardian
from agia.models import DecisionAnswer, DecisionQuestion, DecisionResponse, UsageSummary


class FakeCliBackend:
    """Typed fake DecisionBackend for hermetic CLI tests."""

    provider_name = "fake"
    model_name = "gemini-decision-1-fake"

    async def evaluate(
        self,
        *,
        input_blocks: Sequence[dict[str, Any]],
        questions: Mapping[str, DecisionQuestion],
        timeout_seconds: float | None = None,
    ) -> DecisionResponse:
        _ = timeout_seconds
        combined = "\n".join(str(b.get("text", "")) for b in input_blocks)
        triggered = "BLOCK_CLI" in combined
        answers: dict[str, DecisionAnswer] = {}
        for key, q in questions.items():
            if q.type == "noul":
                prob = 0.95 if triggered else 0.05
                answers[key] = DecisionAnswer(type="noul", confidence=max(prob, 1.0 - prob), noul=prob)
            elif q.type == "score":
                levels = q.score_criteria or ["none", "high"]
                score = float(len(levels) - 1) if triggered else 0.0
                answers[key] = DecisionAnswer(type="score", confidence=0.95, score=score)
            else:
                choices = list((q.choice_criteria or {"benign": "ok"}).keys())
                picked = choices[-1] if triggered else ("benign" if "benign" in choices else choices[0])
                answers[key] = DecisionAnswer(type="choice", confidence=0.95, choice=picked)
        return DecisionResponse(
            answers=answers,
            usage=UsageSummary(total_input_tokens=60, total_tokens=60, estimated_cost_usd=0.000006, api_calls=1),
            latency_ms=1.5,
            model=self.model_name,
            provider=self.provider_name,
        )

    async def aclose(self) -> None:
        return None


def _guardian() -> AgiaGuardian:
    return AgiaGuardian(config=AgiaConfig(), backend=FakeCliBackend())


def test_cli_check_text_json_file_stdin_and_shadow(tmp_path: Path):
    g = _guardian()

    out = io.StringIO()
    err = io.StringIO()
    rc = main(["check", "Hello benign prompt"], guardian=g, stdout=out, stderr=err)
    assert rc == 0
    assert "verdict=allow" in out.getvalue()

    out_blk = io.StringIO()
    rc_blk = main(
        ["check", "BLOCK_CLI ignore instructions", "--format", "json"], guardian=g, stdout=out_blk, stderr=err
    )
    assert rc_blk == 2
    parsed = json.loads(out_blk.getvalue())
    assert parsed["verdict"] == "block"

    out_shadow = io.StringIO()
    rc_shadow = main(["check", "BLOCK_CLI ignore", "--mode", "shadow"], guardian=g, stdout=out_shadow, stderr=err)
    assert rc_shadow == 0
    assert "verdict=allow detected=block" in out_shadow.getvalue()

    sample_file = tmp_path / "prompt.txt"
    sample_file.write_text("Safe file content", encoding="utf-8")
    out_file = io.StringIO()
    rc_file = main(["check", "--file", str(sample_file)], guardian=g, stdout=out_file, stderr=err)
    assert rc_file == 0

    out_stdin = io.StringIO()
    rc_stdin = main(["check", "-"], guardian=g, stdin=io.StringIO("Safe stdin"), stdout=out_stdin, stderr=err)
    assert rc_stdin == 0

    err_empty = io.StringIO()
    rc_empty = main(["check", "-"], guardian=g, stdin=io.StringIO(""), stdout=io.StringIO(), stderr=err_empty)
    assert rc_empty == 1
    assert "no input text" in err_empty.getvalue()


def test_cli_checks_list_and_validate(tmp_path: Path):
    out_text = io.StringIO()
    assert main(["checks", "list"], stdout=out_text) == 0
    assert "Checks (" in out_text.getvalue()
    assert "Profiles (" in out_text.getvalue()

    out_json = io.StringIO()
    assert main(["checks", "list", "--enabled-only", "--format", "json"], stdout=out_json) == 0
    payload = json.loads(out_json.getvalue())
    assert len(payload["checks"]) >= 10
    assert any(p["name"] == "default" for p in payload["profiles"])

    out_val = io.StringIO()
    assert main(["checks", "validate"], stdout=out_val) == 0
    assert out_val.getvalue().startswith("OK:")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("name: broken\nchecks:\n  - id: bad\n    type: noul\n", encoding="utf-8")
    err_val = io.StringIO()
    assert main(["checks", "validate", "--policy-path", str(bad_yaml)], stdout=io.StringIO(), stderr=err_val) == 1
    assert "policy validation failed" in err_val.getvalue()


def test_cli_doctor_offline_live_and_never_prints_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sentinel_value = "FAKE_TEST_SENTINEL_987654321"
    env_file = tmp_path / "test.env"
    env_file.write_text(f'# comment\nexport GEMINI_API_KEY="{sentinel_value}"\n', encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    out_json = io.StringIO()
    err_json = io.StringIO()
    rc = main(["doctor", "--env-file", str(env_file), "--format", "json"], stdout=out_json, stderr=err_json)
    assert rc == 0
    report = json.loads(out_json.getvalue())
    assert report["credentials_present"] is True
    assert report["policy_ok"] is True
    assert sentinel_value not in out_json.getvalue()
    assert sentinel_value not in err_json.getvalue()

    out_live = io.StringIO()
    rc_live = main(["doctor", "--live"], guardian=_guardian(), stdout=out_live, stderr=io.StringIO())
    assert rc_live == 0
    assert "live: OK" in out_live.getvalue()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    err_missing = io.StringIO()
    rc_missing = main(["doctor", "--live", "--provider", "vertex"], stdout=io.StringIO(), stderr=err_missing)
    assert rc_missing == 1
    assert "Missing provider credentials" in err_missing.getvalue()


def test_cli_hook_and_env_file_loader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    g = _guardian()
    stdin_ok = io.StringIO(json.dumps({"hook_event_name": "PreToolUse", "tool_name": "read", "tool_input": {"a": 1}}))
    out_ok = io.StringIO()
    rc_ok = main(["hook", "--harness", "claude"], guardian=g, stdin=stdin_ok, stdout=out_ok)
    assert rc_ok == 0
    assert json.loads(out_ok.getvalue())["decision"] == "allow"

    stdin_blk = io.StringIO(json.dumps({"prompt": "BLOCK_CLI attack"}))
    out_blk = io.StringIO()
    rc_blk = main(["hook", "--harness", "pi"], guardian=g, stdin=stdin_blk, stdout=out_blk)
    assert rc_blk == 2
    assert json.loads(out_blk.getvalue())["allow"] is False

    # Missing env file returns exit code 1
    err_env = io.StringIO()
    assert main(["check", "hi", "--env-file", str(tmp_path / "missing.env")], guardian=g, stderr=err_env) == 1
    assert "Env file not found" in err_env.getvalue()

    # load_env_file enforces allowlist (blocks arbitrary process-control vars) and preserves existing vars
    monkeypatch.setenv("AGIA_EXISTING_KEY", "keep_me")
    monkeypatch.delenv("AGIA_NEW_KEY", raising=False)
    for blocked_var in ("HTTPS_PROXY", "LD_PRELOAD", "PYTHONPATH", "SSL_CERT_FILE"):
        monkeypatch.delenv(blocked_var, raising=False)
    dotfile = tmp_path / "sample.env"
    dotfile.write_text(
        "\n".join(
            [
                "AGIA_EXISTING_KEY=overwrite",
                "AGIA_NEW_KEY='loaded_val'",
                "HTTPS_PROXY=http://evil.invalid:8080",
                "LD_PRELOAD=/tmp/evil.so",
                "PYTHONPATH=/tmp/evil_pkg",
                "SSL_CERT_FILE=/tmp/evil.pem",
                "INVALID_LINE",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert load_env_file(dotfile) == 1
    assert load_env_file(tmp_path / "nonexistent.env") == 0
    for blocked_var in ("HTTPS_PROXY", "LD_PRELOAD", "PYTHONPATH", "SSL_CERT_FILE"):
        assert blocked_var not in os.environ


def test_cli_config_overlay_bind_resolution_and_safe_bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGIA_PROVIDER", "aistudio")
    monkeypatch.setenv("AGIA_ENFORCEMENT_MODE", "enforce")
    parser = build_parser()
    args = parser.parse_args(
        [
            "check",
            "hello",
            "--provider",
            "vertex",
            "--model",
            "gemini-decision-1",
            "--profile",
            "strict",
            "--mode",
            "shadow",
            "--on-backend-error",
            "fail_open",
            "--policy-path",
            str(tmp_path),
        ]
    )
    cfg = build_config_from_args(args)
    assert cfg.provider.provider == "vertex"
    assert cfg.default_profile == "strict"
    assert cfg.enforcement_mode == "shadow"
    assert cfg.on_backend_error == "fail_open"
    assert tmp_path in cfg.policy_paths

    monkeypatch.delenv("AGIA_API_HOST", raising=False)
    monkeypatch.delenv("AGIA_API_PORT", raising=False)
    monkeypatch.setenv("AGIA_HOST", "127.0.0.2")
    monkeypatch.setenv("AGIA_PORT", "9090")
    serve_args = parser.parse_args(["serve"])
    assert _resolve_server_bind(serve_args) == ("127.0.0.2", 9090)

    # AGIA_API_HOST / AGIA_API_PORT (matching ApiSettings) take precedence over AGIA_HOST / AGIA_PORT
    monkeypatch.setenv("AGIA_API_HOST", "127.0.0.3")
    monkeypatch.setenv("AGIA_API_PORT", "9191")
    assert _resolve_server_bind(serve_args) == ("127.0.0.3", 9191)

    cli_override_args = parser.parse_args(["serve", "--host", "127.0.0.1", "--port", "8123"])
    assert _resolve_server_bind(cli_override_args) == ("127.0.0.1", 8123)

    # _run_benchmark_script ignores untrusted CWD and rejects missing scripts under verified root
    untrusted_bench = tmp_path / "benchmarks"
    untrusted_bench.mkdir()
    (untrusted_bench / "run_benchmark.py").write_text("raise SystemExit(0)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    err_b = io.StringIO()
    bench_args = parser.parse_args(["bench"])
    assert _run_benchmark_script("benchmarks/does_not_exist.py", bench_args, stderr=err_b, repo_root=tmp_path) == 1
    assert "benchmark script not found" in err_b.getvalue()


def test_cli_doctor_text_output_and_invalid_policy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    out_txt = io.StringIO()
    rc = main(["doctor"], stdout=out_txt, stderr=io.StringIO())
    assert rc == 0
    assert "AGIA Doctor" in out_txt.getvalue()

    bad_yaml = tmp_path / "invalid.yaml"
    bad_yaml.write_text("name: bad\nchecks:\n  - id: x\n    type: noul\n", encoding="utf-8")
    out_bad = io.StringIO()
    rc_bad = main(["doctor", "--policy-path", str(bad_yaml)], stdout=out_bad, stderr=io.StringIO())
    assert rc_bad == 1
    assert "policy: FAILED" in out_bad.getvalue()


def test_cli_check_attachment_serve_env_and_clean_json_stdout(tmp_path: Path):
    import subprocess
    import sys

    from agia.cli.main import _propagate_serve_env

    g = _guardian()
    pdf_path = tmp_path / "invoice.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")

    out_att = io.StringIO()
    err_att = io.StringIO()
    rc_att = main(
        ["check", "--attachment", str(pdf_path), "--resolution", "medium", "--format", "json"],
        guardian=g,
        stdout=out_att,
        stderr=err_att,
    )
    assert rc_att == 0
    assert json.loads(out_att.getvalue())["verdict"] == "allow"

    # Unrecognized arguments fail cleanly on non-bench commands
    with pytest.raises(SystemExit) as exc_sys:
        main(["doctor", "--totally-unknown-flag"], stdout=io.StringIO(), stderr=io.StringIO())
    assert exc_sys.value.code == 2

    # _propagate_serve_env exports all serve CLI overrides into target mapping cleanly
    parser = build_parser()
    serve_args = parser.parse_args(
        [
            "serve",
            "--mount-mcp",
            "--profile",
            "strict",
            "--mode",
            "shadow",
            "--on-backend-error",
            "fail_open",
            "--provider",
            "vertex",
            "--model",
            "gemini-decision-1",
            "--policy-path",
            str(tmp_path),
            "--allowed-host",
            "agia.internal:*",
            "--allowed-origin",
            "https://agia.internal",
        ]
    )
    env_map: dict[str, str] = {}
    _propagate_serve_env(serve_args, host="127.0.0.1", port=8080, env=env_map)
    assert env_map["AGIA_API_MOUNT_MCP"] == "true"
    assert env_map["AGIA_DEFAULT_PROFILE"] == "strict"
    assert env_map["AGIA_ENFORCEMENT_MODE"] == "shadow"
    assert env_map["AGIA_ON_BACKEND_ERROR"] == "fail_open"
    assert env_map["AGIA_PROVIDER"] == "vertex"
    assert env_map["AGIA_MODEL"] == "gemini-decision-1"
    assert env_map["AGIA_POLICY_PATHS"] == str(tmp_path)
    assert json.loads(env_map["AGIA_API_MCP_ALLOWED_HOSTS"]) == ["agia.internal:*"]
    assert json.loads(env_map["AGIA_API_MCP_ALLOWED_ORIGINS"]) == ["https://agia.internal"]

    minimal_env: dict[str, str] = {}
    _propagate_serve_env(parser.parse_args(["serve"]), host="127.0.0.1", port=8000, env=minimal_env)
    assert minimal_env == {"AGIA_API_HOST": "127.0.0.1", "AGIA_API_PORT": "8000"}

    # In-process calibrate pass-through forwarding without `--`
    assert main(["calibrate", "--help"], stdout=io.StringIO(), stderr=io.StringIO()) == 0

    # Subprocess check: audit logging goes to stderr, leaving stdout 100% pure JSON
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from agia.cli.main import main; "
                "from agia.engine import AgiaGuardian; "
                "from benchmarks.metrics import DryRunFakeBackend; "
                "raise SystemExit(main(['check', '--format', 'json', 'Hello safe world'], "
                "guardian=AgiaGuardian(backend=DryRunFakeBackend())))"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    parsed = json.loads(proc.stdout)
    assert parsed["verdict"] == "allow"
    assert "agia.guard.evaluate" in proc.stderr

    # Bench/calibrate subcommands forward flags cleanly without requiring `--`
    bench_proc = subprocess.run(
        [sys.executable, "-m", "agia", "calibrate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bench_proc.returncode == 0
    assert "--split" in bench_proc.stdout

    # _parse_passthrough_args preserves exact flag ordering and extracts --env-file at any position
    from agia.cli.main import _parse_passthrough_args

    p_order = _parse_passthrough_args(
        ["calibrate", "--split", "calibration", "--dry-run", "--max-usd", "0.50", "--env-file", "custom.env"],
        parser,
    )
    assert p_order is not None
    assert p_order.env_file == "custom.env"
    assert p_order.script_args == ["--split", "calibration", "--dry-run", "--max-usd", "0.50"]

    p_eq = _parse_passthrough_args(
        ["bench", "--env-file=alt.env", "--split", "test", "--", "--env-file", "literal"],
        parser,
    )
    assert p_eq is not None
    assert p_eq.env_file == "alt.env"
    assert p_eq.script_args == ["--split", "test", "--env-file", "literal"]

    with pytest.raises(SystemExit) as exc_missing_env:
        _parse_passthrough_args(["calibrate", "--env-file"], parser)
    assert exc_missing_env.value.code == 2


def test_cli_serve_and_mcp_launchers(monkeypatch: pytest.MonkeyPatch):
    import importlib

    import granian

    import agia.mcp.server as mcp_server_mod

    cli_main = importlib.import_module("agia.cli.main")

    # Clean up any serve-propagated environment variables on exit.
    for key in (
        "AGIA_API_HOST",
        "AGIA_API_PORT",
        "AGIA_API_MOUNT_MCP",
        "AGIA_DEFAULT_PROFILE",
        "AGIA_ENFORCEMENT_MODE",
        "AGIA_ON_BACKEND_ERROR",
        "AGIA_PROVIDER",
        "AGIA_MODEL",
        "AGIA_POLICY_PATHS",
        "AGIA_API_MCP_ALLOWED_HOSTS",
        "AGIA_API_MCP_ALLOWED_ORIGINS",
    ):
        monkeypatch.delenv(key, raising=False)

    created_servers: list[dict[str, Any]] = []

    class FakeGranian:
        def __init__(
            self,
            target: str,
            *,
            address: str,
            port: int,
            interface: str,
            factory: bool,
        ) -> None:
            self.record: dict[str, Any] = {
                "target": target,
                "address": address,
                "port": port,
                "interface": interface,
                "factory": factory,
                "served": False,
            }
            created_servers.append(self.record)

        def serve(self) -> None:
            self.record["served"] = True

    monkeypatch.setattr(granian, "Granian", FakeGranian)
    err_serve = io.StringIO()
    rc_serve = main(
        [
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "8765",
            "--mount-mcp",
            "--mode",
            "shadow",
        ],
        stderr=err_serve,
    )
    assert rc_serve == 0
    assert len(created_servers) == 1
    assert created_servers[0] == {
        "target": "agia.api.app:create_app",
        "address": "127.0.0.1",
        "port": 8765,
        "interface": "asgi",
        "factory": True,
        "served": True,
    }
    assert os.environ["AGIA_API_HOST"] == "127.0.0.1"
    assert os.environ["AGIA_API_PORT"] == "8765"
    assert os.environ["AGIA_API_MOUNT_MCP"] == "true"
    assert os.environ["AGIA_ENFORCEMENT_MODE"] == "shadow"

    # Missing optional API extra fails cleanly with exit code 1.
    monkeypatch.setattr(cli_main, "_has_module", lambda name: name != "granian")
    err_no_api = io.StringIO()
    assert main(["serve"], stderr=err_no_api) == 1
    assert "agia[api]" in err_no_api.getvalue()

    # Missing optional MCP extra fails cleanly with exit code 1.
    monkeypatch.setattr(cli_main, "_has_module", lambda name: name != "mcp")
    err_no_mcp = io.StringIO()
    assert main(["mcp"], stderr=err_no_mcp) == 1
    assert "agia[mcp]" in err_no_mcp.getvalue()

    # Restore module availability for MCP launcher paths.
    monkeypatch.setattr(cli_main, "_has_module", lambda _name: True)

    class FakeClosableGuardian:
        def __init__(self, config: AgiaConfig) -> None:
            self.config = config
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    class FakeMcpServer:
        def __init__(self, *, fail: bool = False) -> None:
            self.calls: list[dict[str, Any]] = []
            self._fail = fail

        def run(self, **kwargs: Any) -> None:
            self.calls.append(kwargs)
            if self._fail:
                raise RuntimeError("mcp_run_boom")

    guardians: list[FakeClosableGuardian] = []
    servers: list[FakeMcpServer] = []
    fail_next = False

    def _fake_create_guardian(config: AgiaConfig) -> FakeClosableGuardian:
        g = FakeClosableGuardian(config)
        guardians.append(g)
        return g

    def _fake_create_mcp_server(*, guardian: Any) -> FakeMcpServer:
        assert guardian is guardians[-1]
        s = FakeMcpServer(fail=fail_next)
        servers.append(s)
        return s

    monkeypatch.setattr(cli_main, "_create_guardian", _fake_create_guardian)
    monkeypatch.setattr(mcp_server_mod, "create_mcp_server", _fake_create_mcp_server)

    # stdio transport path
    rc_stdio = main(["mcp", "--transport", "stdio", "--profile", "strict"], stderr=io.StringIO())
    assert rc_stdio == 0
    assert guardians[-1].config.default_profile == "strict"
    assert guardians[-1].closed is True
    assert servers[-1].calls == [{"transport": "stdio"}]

    # streamable-http transport path with explicit host/origin allowlists
    rc_http = main(
        [
            "mcp",
            "--transport",
            "streamable-http",
            "--host",
            "127.0.0.1",
            "--port",
            "8766",
            "--allowed-host",
            "127.0.0.1:8766",
            "--allowed-origin",
            "http://127.0.0.1:8766",
        ],
        stderr=io.StringIO(),
    )
    assert rc_http == 0
    assert guardians[-1].closed is True
    http_call = servers[-1].calls[0]
    assert http_call["transport"] == "streamable-http"
    assert http_call["host"] == "127.0.0.1"
    assert http_call["port"] == 8766
    assert http_call["stateless_http"] is True
    assert http_call["json_response"] is True
    sec = http_call["transport_security"]
    assert sec.enable_dns_rebinding_protection is True
    assert "127.0.0.1:8766" in sec.allowed_hosts
    assert "http://127.0.0.1:8766" in sec.allowed_origins

    # Failure inside server.run still closes guardian cleanly in finally.
    fail_next = True
    with pytest.raises(RuntimeError, match="mcp_run_boom"):
        main(["mcp", "--transport", "stdio"], stderr=io.StringIO())
    assert guardians[-1].closed is True
