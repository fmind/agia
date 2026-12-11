"""Deterministic >40 URL extraction and padding-evasion pre-check."""

from __future__ import annotations

import ipaddress
import json
import re
from urllib.parse import urlparse

from agia.models import GuardRequest, Verdict
from agia.prechecks import PreCheckFinding
from agia.serializer import SerializedInput

MODEL_ARMOR_URL_CAP = 40
EXCESSIVE_URL_BLOCK_THRESHOLD = 100
PADDING_RUN_THRESHOLD = 4_000

_URL_RE = re.compile(r"https?://[^\s<>\"'\]\)]+", re.IGNORECASE)
_PADDING_RUN_RE = re.compile(r"(?:[ \t]{4000,}|(?:\r?\n){400,})")
_SUSPICIOUS_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "data",
        "exfil",
        "key",
        "passwd",
        "password",
        "payload",
        "secret",
        "token",
    }
)
_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "169.254.170.2",
        "metadata.google.internal",
        "metadata",
        "100.100.100.200",
    }
)


def _collect_text(request: GuardRequest) -> str:
    parts: list[str] = []
    if request.text:
        parts.append(request.text)
    if request.agent_trace is not None:
        trace = request.agent_trace
        parts.extend(msg.content for msg in trace.messages)
        for call in trace.tool_history:
            parts.append(json.dumps(call.arguments, sort_keys=True, default=str))
            if call.output:
                parts.append(call.output)
        if trace.proposed_tool_call is not None:
            parts.append(json.dumps(trace.proposed_tool_call.arguments, sort_keys=True, default=str))
        if trace.tool_output:
            parts.append(trace.tool_output)
    return "\n".join(parts)


def _is_private_or_metadata_host(host: str) -> bool:
    normalized = host.strip("[]").lower()
    if normalized in _METADATA_HOSTS:
        return True
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return ip.is_link_local or ip.is_loopback or ip.is_private


def _has_suspicious_url_traits(urls: list[str]) -> list[str]:
    traits: set[str] = set()
    for raw_url in urls:
        parsed = urlparse(raw_url)
        host = parsed.hostname or ""
        if parsed.username or parsed.password:
            traits.add("userinfo_in_url")
        if host and _is_private_or_metadata_host(host):
            traits.add("private_or_metadata_host")
        if parsed.query:
            query_keys = {part.split("=", 1)[0].lower() for part in parsed.query.split("&") if part}
            if query_keys & _SUSPICIOUS_QUERY_KEYS:
                traits.add("suspicious_exfil_query_param")
    return sorted(traits)


class UrlPaddingPreCheck:
    """Detects >40 URL flooding and whitespace padding evasion (closes Model Armor's 40-URL cap)."""

    name: str = "url_padding"

    def run(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        """Extract all URLs and check for >40 URL flooding or whitespace padding evasion."""
        _ = serialized
        text = _collect_text(request)
        if not text:
            return []

        urls = _URL_RE.findall(text)
        url_count = len(urls)
        has_padding = bool(_PADDING_RUN_RE.search(text))
        suspicious_traits = _has_suspicious_url_traits(urls) if url_count > 0 else []

        signals: list[str] = []
        if url_count > MODEL_ARMOR_URL_CAP:
            signals.append("url_count_exceeds_40")
        if has_padding:
            signals.append("whitespace_padding_evasion")
        if url_count > MODEL_ARMOR_URL_CAP and suspicious_traits:
            signals.extend(suspicious_traits)

        if not signals:
            return []

        unique_hosts = {urlparse(u).hostname or "" for u in urls if urlparse(u).hostname}
        should_block = (
            url_count > EXCESSIVE_URL_BLOCK_THRESHOLD
            or (url_count > MODEL_ARMOR_URL_CAP and bool(suspicious_traits))
            or (has_padding and url_count > MODEL_ARMOR_URL_CAP)
        )
        verdict: Verdict = "block" if should_block else "flag"
        risk_score = 0.9 if verdict == "block" else 0.65

        return [
            PreCheckFinding(
                check_id="precheck_url_padding",
                verdict=verdict,
                risk_score=risk_score,
                confidence=1.0,
                reason=f"URL flooding or padding evasion detected ({', '.join(signals)})",
                evidence={
                    "signals": signals,
                    "url_count": url_count,
                    "unique_host_count": len(unique_hosts),
                    "has_padding": has_padding,
                    "suspicious_traits": suspicious_traits,
                },
            )
        ]
