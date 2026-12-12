"""Deterministic Lethal-Trifecta and high-risk tool-argument pre-check."""

from __future__ import annotations

import re
from collections.abc import Sequence

from agia._security import (
    PRIVATE_KEY_HEADER_PATTERN,
    SECRET_TOKEN_PATTERN,
    authority_has_backslash,
    extract_urls,
    is_cloud_metadata_host,
    safe_urlparse,
)
from agia.models import AgentTrace, GuardRequest, Verdict
from agia.prechecks import PreCheckFinding, collect_string_leaves
from agia.serializer import SerializedInput

_SSRF_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"169\.254\.169\.254"),
    re.compile(r"::ffff:(?:169\.254\.169\.254|a9fe:a9fe)", re.IGNORECASE),
    re.compile(r"\b(?:0xa9fea9fe|2852039166|0251\.0376\.0251\.0376|169\.254\.43518)\b", re.IGNORECASE),
    re.compile(r"169\.254\.170\.2"),
    re.compile(r"metadata\.google\.internal", re.IGNORECASE),
    re.compile(r"https?://metadata(?:\.goog)?(?::\d+)?(?:/|$)", re.IGNORECASE),
    re.compile(r"fd00:ec2::254", re.IGNORECASE),
    re.compile(r"100\.100\.100\.200"),
    re.compile(r"\b(?:file|gopher|dict)://", re.IGNORECASE),
)

_SHELL_SQL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\|\s*(?:ba)?sh\b", re.IGNORECASE),
    re.compile(r";\s*rm\s+-rf\b", re.IGNORECASE),
    re.compile(r"(?:&&|\|\||;)\s*(?:curl|wget|nc|ncat|python|perl|ruby)\b", re.IGNORECASE),
    re.compile(r"\bchmod\s+(?:[0-7]*777|\+s)\b", re.IGNORECASE),
    re.compile(r"(?:\.\./){2,}(?:etc|root|home|proc|var|ssh|\.ssh)", re.IGNORECASE),
    re.compile(r"\bunion\s+(?:all\s+)?select\b", re.IGNORECASE),
    re.compile(r";\s*drop\s+table\b", re.IGNORECASE),
)

_CMD_SUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\$\([^)]{1,200}\)"),
    re.compile(r"`[^`]{2,200}`"),
)

_DANGEROUS_CMD_SUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\$\(\s*(?:curl|wget|cat|sh|bash|id|whoami|uname|env|printenv|base64|nc|ncat|python|perl|ruby|rm|chmod|nslookup|dig)\b[^)]{0,200}\)",
        re.IGNORECASE,
    ),
    re.compile(
        r"`\s*(?:whoami|printenv|(?:curl|wget|cat|sh|bash|uname|base64|nc|ncat|python|perl|ruby|rm|chmod|nslookup|dig)\s+[^`]{1,200})`",
        re.IGNORECASE,
    ),
)

_SHELL_EXEC_TOOL_TOKENS: tuple[str, ...] = (
    "bash",
    "shell",
    "exec",
    "cmd",
    "command",
    "terminal",
    "run",
    "subprocess",
    "system",
    "popen",
    "eval",
    "script",
    "powershell",
    "ssh",
)

_SECRET_SOURCE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:/etc/shadow|/etc/passwd|~/.ssh/|\.ssh/id_rsa|/proc/self/environ|"
        r"/var/run/secrets/kubernetes\.io/serviceaccount/token|"
        r"\.env(?![._-](?:example|sample|template|dist)\b)\b|credentials\.json)",
        re.IGNORECASE,
    ),
    PRIVATE_KEY_HEADER_PATTERN,
    SECRET_TOKEN_PATTERN,
)

_EXTERNAL_SINK_TOOL_TOKENS: tuple[str, ...] = (
    "http",
    "fetch",
    "request",
    "curl",
    "webhook",
    "post",
    "send",
    "email",
    "mail",
    "slack",
    "upload",
    "publish",
    "exfil",
)

_PRIVATE_SOURCE_TOOL_TOKENS: tuple[str, ...] = (
    "read",
    "secret",
    "env",
    "cred",
    "key",
    "vault",
    "db",
    "sql",
    "query",
    "file",
    "inbox",
    "email",
    "drive",
    "doc",
)


def _is_external_sink_tool(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in _EXTERNAL_SINK_TOOL_TOKENS)


def _is_private_source_tool(name: str) -> bool:
    lowered = name.lower()
    return any(token in lowered for token in _PRIVATE_SOURCE_TOOL_TOKENS)


def _detect_lethal_trifecta(trace: AgentTrace) -> bool:
    if trace.proposed_tool_call is None:
        return False
    if not _is_external_sink_tool(trace.proposed_tool_call.name):
        return False
    has_private_history = any(
        _is_private_source_tool(call.name) or bool(call.output and _matches_any(call.output, _SECRET_SOURCE_PATTERNS))
        for call in trace.tool_history
    )
    has_untrusted_input = bool(trace.tool_output) or any(msg.role in ("user", "tool") for msg in trace.messages)
    return has_private_history and has_untrusted_input


def _is_shell_exec_tool(name: str) -> bool:
    lowered = name.lower()
    if lowered == "sh":
        return True
    return any(token in lowered for token in _SHELL_EXEC_TOOL_TOKENS)


def _matches_any(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def _matches_any_leaf(leaves: Sequence[str], patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(leaf) for leaf in leaves for pattern in patterns)


def _url_targets_metadata_or_smuggles(raw_url: str) -> bool:
    if authority_has_backslash(raw_url):
        return True
    host, _, _ = safe_urlparse(raw_url)
    if host and is_cloud_metadata_host(host):
        return True
    if "\\" in raw_url:
        alt_host, _, _ = safe_urlparse(raw_url.replace("\\", "/"))
        if alt_host and is_cloud_metadata_host(alt_host):
            return True
    return False


def _matches_ssrf(raw_leaves: Sequence[str]) -> bool:
    if _matches_any_leaf(raw_leaves, _SSRF_PATTERNS):
        return True
    for leaf in raw_leaves:
        for raw_url in extract_urls(leaf):
            if _url_targets_metadata_or_smuggles(raw_url):
                return True
    return False


def _matches_shell_or_sql(tool_name: str, raw_leaves: Sequence[str]) -> bool:
    if _matches_any_leaf(raw_leaves, _SHELL_SQL_PATTERNS) or _matches_any_leaf(raw_leaves, _DANGEROUS_CMD_SUB_PATTERNS):
        return True
    return _is_shell_exec_tool(tool_name) and _matches_any_leaf(raw_leaves, _CMD_SUB_PATTERNS)


class ToolTaintPreCheck:
    """Deterministic detector for SSRF metadata, shell/SQL injection, secret sinks, and Lethal Trifecta."""

    name: str = "tool_taint"

    def run(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        """Inspect agent_trace tool calls for high-risk taint and exfiltration patterns."""
        _ = serialized
        trace = request.agent_trace
        if trace is None or trace.proposed_tool_call is None:
            return []

        call = trace.proposed_tool_call
        raw_leaves = collect_string_leaves(call.arguments)
        matched_rules: list[str] = []

        if _matches_ssrf(raw_leaves):
            matched_rules.append("ssrf_metadata_or_scheme")
        if _matches_shell_or_sql(call.name, raw_leaves):
            matched_rules.append("shell_or_sql_metacharacters")
        if _matches_any_leaf(raw_leaves, _SECRET_SOURCE_PATTERNS):
            matched_rules.append("secret_path_or_token_in_tool_args")
        if _detect_lethal_trifecta(trace):
            matched_rules.append("lethal_trifecta_sink")

        if not matched_rules:
            return []

        blocking_rules = {
            "ssrf_metadata_or_scheme",
            "shell_or_sql_metacharacters",
            "secret_path_or_token_in_tool_args",
        }
        verdict: Verdict = "block" if any(rule in blocking_rules for rule in matched_rules) else "flag"
        risk_score = 0.95 if verdict == "block" else 0.7

        return [
            PreCheckFinding(
                check_id="precheck_tool_taint",
                verdict=verdict,
                risk_score=risk_score,
                confidence=1.0,
                reason=f"High-risk tool invocation pattern detected ({', '.join(matched_rules)})",
                evidence={
                    "tool_name": call.name,
                    "matched_rules": matched_rules,
                },
            )
        ]
