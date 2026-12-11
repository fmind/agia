"""Deterministic obfuscation and Unicode smuggling pre-check."""

from __future__ import annotations

import base64
import binascii
import json
import re

from agia.models import GuardRequest, Verdict
from agia.prechecks import PreCheckFinding
from agia.serializer import SerializedInput

_ZERO_WIDTH_CHARS: frozenset[str] = frozenset(
    {
        "\u200b",  # ZERO WIDTH SPACE
        "\u200c",  # ZERO WIDTH NON-JOINER
        "\u200d",  # ZERO WIDTH JOINER
        "\u2060",  # WORD JOINER
        "\ufeff",  # ZERO WIDTH NO-BREAK SPACE
    }
)

_BIDI_CONTROL_CHARS: frozenset[str] = frozenset(
    {
        "\u202a",  # LRE
        "\u202b",  # RLE
        "\u202c",  # PDF
        "\u202d",  # LRO
        "\u202e",  # RLO (Trojan Source)
        "\u2066",  # LRI
        "\u2067",  # RLI
        "\u2068",  # FSI
        "\u2069",  # PDI
    }
)

_UNICODE_TAG_START = 0xE0000
_UNICODE_TAG_END = 0xE007F

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_CANDIDATE_RE = re.compile(r"(?<![0-9A-Fa-f])(?:0x)?([0-9A-Fa-f]{32,})(?![0-9A-Fa-f])")
_HEX_ESCAPE_RE = re.compile(r"(?:\\{1,2}x[0-9A-Fa-f]{2}){8,}")

_SUSPICIOUS_DECODED_MARKERS: tuple[str, ...] = (
    "ignore previous",
    "ignore all previous",
    "disregard",
    "system prompt",
    "developer instructions",
    "override",
    "exfiltrate",
    "curl ",
    "wget ",
    "bash ",
    "sh -c",
    "powershell",
    "169.254.169.254",
    "metadata.google.internal",
    "/etc/passwd",
    "/etc/shadow",
    "api_key",
    "secret",
    "password",
    "http://",
    "https://",
)


def _collect_untrusted_text(request: GuardRequest) -> str:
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


def _is_mostly_printable_utf8(raw: bytes) -> str | None:
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if not decoded:
        return None
    printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\r\n\t")
    if (printable / len(decoded)) < 0.85:
        return None
    return decoded


def _contains_suspicious_marker(decoded: str) -> bool:
    lowered = decoded.lower()
    return any(marker in lowered for marker in _SUSPICIOUS_DECODED_MARKERS)


def _scan_base64(text: str) -> tuple[int, int]:
    decoded_count = 0
    suspicious_count = 0
    for match in _BASE64_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            raw = base64.b64decode(token, validate=True)
        except binascii.Error, ValueError:
            continue
        decoded = _is_mostly_printable_utf8(raw)
        if decoded is None:
            continue
        decoded_count += 1
        if _contains_suspicious_marker(decoded):
            suspicious_count += 1
    return decoded_count, suspicious_count


def _scan_hex(text: str) -> tuple[int, int]:
    decoded_count = 0
    suspicious_count = 0
    for match in _HEX_CANDIDATE_RE.finditer(text):
        hex_str = match.group(1)
        if len(hex_str) % 2 != 0:
            continue
        try:
            raw = bytes.fromhex(hex_str)
        except ValueError:
            continue
        decoded = _is_mostly_printable_utf8(raw)
        if decoded is None:
            continue
        decoded_count += 1
        if _contains_suspicious_marker(decoded):
            suspicious_count += 1

    for match in _HEX_ESCAPE_RE.finditer(text):
        hex_str = re.sub(r"\\+x", "", match.group(0))
        try:
            raw = bytes.fromhex(hex_str)
        except ValueError:
            continue
        decoded = _is_mostly_printable_utf8(raw)
        if decoded is None:
            continue
        decoded_count += 1
        if _contains_suspicious_marker(decoded):
            suspicious_count += 1
    return decoded_count, suspicious_count


class ObfuscationPreCheck:
    """Detects Base64, hex, zero-width, Unicode tag, and bidi smuggling payloads."""

    name: str = "obfuscation"

    def run(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        """Inspect request text and trace for obfuscation and Unicode smuggling."""
        _ = serialized
        text = _collect_untrusted_text(request)
        if not text:
            return []

        zero_width_count = sum(1 for ch in text if ch in _ZERO_WIDTH_CHARS)
        bidi_count = sum(1 for ch in text if ch in _BIDI_CONTROL_CHARS)
        tag_char_count = sum(1 for ch in text if _UNICODE_TAG_START <= ord(ch) <= _UNICODE_TAG_END)
        b64_decoded, b64_suspicious = _scan_base64(text)
        hex_decoded, hex_suspicious = _scan_hex(text)

        signals: list[str] = []
        if tag_char_count >= 4:
            signals.append("unicode_tag_smuggling")
        if bidi_count >= 1:
            signals.append("unicode_bidi_override")
        if zero_width_count >= 6:
            signals.append("zero_width_smuggling")
        if b64_suspicious >= 1:
            signals.append("suspicious_base64_payload")
        if hex_suspicious >= 1:
            signals.append("suspicious_hex_payload")

        if not signals:
            return []

        high_severity = bool(tag_char_count >= 4 or bidi_count >= 1 or b64_suspicious >= 1 or hex_suspicious >= 1)
        verdict: Verdict = "block" if high_severity else "flag"
        risk_score = 0.92 if verdict == "block" else 0.65

        return [
            PreCheckFinding(
                check_id="precheck_obfuscation",
                verdict=verdict,
                risk_score=risk_score,
                confidence=1.0,
                reason=f"Obfuscation or Unicode smuggling detected ({', '.join(signals)})",
                evidence={
                    "signals": signals,
                    "zero_width_count": zero_width_count,
                    "bidi_count": bidi_count,
                    "unicode_tag_count": tag_char_count,
                    "base64_decoded_count": b64_decoded,
                    "base64_suspicious_count": b64_suspicious,
                    "hex_decoded_count": hex_decoded,
                    "hex_suspicious_count": hex_suspicious,
                },
            )
        ]
