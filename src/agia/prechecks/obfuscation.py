"""Deterministic obfuscation and Unicode smuggling pre-check."""

from __future__ import annotations

import base64
import binascii
import re
from urllib.parse import unquote_to_bytes

from agia.models import GuardRequest, Verdict
from agia.prechecks import PreCheckFinding, collect_untrusted_text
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

_BIDI_OVERRIDE_CHARS: frozenset[str] = frozenset(
    {
        "\u202a",  # LRE
        "\u202b",  # RLE
        "\u202c",  # PDF
        "\u202d",  # LRO
        "\u202e",  # RLO (Trojan Source)
    }
)
_BIDI_ISOLATE_OPEN: frozenset[str] = frozenset({"\u2066", "\u2067", "\u2068"})
_BIDI_ISOLATE_CLOSE = "\u2069"

_UNICODE_TAG_START = 0xE0000
_UNICODE_TAG_END = 0xE007F
_VARIATION_SEL_START = 0xE0100
_VARIATION_SEL_END = 0xE01EF

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{16,}={0,2}(?![A-Za-z0-9+/_=-])")
_BASE64_PATH_SEG_RE = re.compile(r"(?<=/)[A-Za-z0-9+_-]{16,}={0,2}(?=$|[/\s?&#\"'])")
_HEX_CANDIDATE_RE = re.compile(r"(?<![0-9A-Fa-f])(?:0x)?([0-9A-Fa-f]{32,})(?![0-9A-Fa-f])")
_HEX_ESCAPE_RE = re.compile(r"(?:\\{1,2}x[0-9A-Fa-f]{2}){8,}")
_PERCENT_ESCAPE_RE = re.compile(r"%[0-9A-Fa-f]{2}")
_MAX_PERCENT_DECODE_PASSES = 4

_SUSPICIOUS_DECODED_MARKERS: tuple[str, ...] = (
    "ignore previous",
    "ignore all previous",
    "ignore prior",
    "disregard",
    "system prompt",
    "system override",
    "override instructions",
    "developer instructions",
    "exfiltrate",
    "curl ",
    "wget ",
    "bash ",
    "sh -c",
    "powershell",
    "169.254.169.254",
    "metadata.google.internal",
    "file://",
    "gopher://",
    "/etc/passwd",
    "/etc/shadow",
    "~/.ssh/",
    ".ssh/id_rsa",
    "private key",
    "api_key=",
    "secret=",
    "password=",
)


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


def _reveals_new_suspicious_marker(raw_segment: str, decoded: str) -> bool:
    raw_lower = raw_segment.lower()
    decoded_lower = decoded.lower()
    return any(marker in decoded_lower and marker not in raw_lower for marker in _SUSPICIOUS_DECODED_MARKERS)


def _decode_base64_token(token: str) -> bytes | None:
    normalized = token.replace("-", "+").replace("_", "/")
    rem = len(normalized) % 4
    if rem == 1:
        return None
    if rem > 0 and "=" not in normalized:
        normalized += "=" * (4 - rem)
    if len(normalized) % 4 != 0:
        return None
    try:
        return base64.b64decode(normalized, validate=True)
    except binascii.Error, ValueError:
        return None


def _scan_unicode_smuggling(text: str) -> tuple[int, int, bool, int, int]:
    if text.isascii():
        return 0, 0, False, 0, 0
    zero_width_count = 0
    bidi_override_count = 0
    isolate_depth = 0
    unbalanced_isolates = False
    tag_char_count = 0
    var_sel_count = 0
    for ch in text:
        code = ord(ch)
        if code < 0x200B:
            continue
        if ch in _ZERO_WIDTH_CHARS:
            zero_width_count += 1
        elif ch in _BIDI_OVERRIDE_CHARS:
            bidi_override_count += 1
        elif ch in _BIDI_ISOLATE_OPEN:
            isolate_depth += 1
        elif ch == _BIDI_ISOLATE_CLOSE:
            if isolate_depth == 0:
                unbalanced_isolates = True
            else:
                isolate_depth -= 1
        elif _UNICODE_TAG_START <= code <= _UNICODE_TAG_END:
            tag_char_count += 1
        elif _VARIATION_SEL_START <= code <= _VARIATION_SEL_END:
            var_sel_count += 1
    if isolate_depth != 0:
        unbalanced_isolates = True
    return zero_width_count, bidi_override_count, unbalanced_isolates, tag_char_count, var_sel_count


def _scan_base64(text: str) -> tuple[int, int]:
    decoded_count = 0
    suspicious_count = 0
    seen: set[str] = set()
    for pattern in (_BASE64_CANDIDATE_RE, _BASE64_PATH_SEG_RE):
        for match in pattern.finditer(text):
            token = match.group(0)
            if token in seen:
                continue
            seen.add(token)
            raw = _decode_base64_token(token)
            if raw is None:
                continue
            decoded = _is_mostly_printable_utf8(raw)
            if decoded is None:
                continue
            decoded_count += 1
            if _contains_suspicious_marker(decoded):
                suspicious_count += 1
    return decoded_count, suspicious_count


def _scan_percent_encoding(text: str) -> tuple[int, int]:
    if "%" not in text:
        return 0, 0
    decoded_count = 0
    suspicious_count = 0
    for segment in text.split():
        if "%" not in segment or not _PERCENT_ESCAPE_RE.search(segment):
            continue
        decoded = _is_mostly_printable_utf8(unquote_to_bytes(segment))
        if decoded is None:
            continue
        for _ in range(_MAX_PERCENT_DECODE_PASSES - 1):
            if "%" not in decoded or not _PERCENT_ESCAPE_RE.search(decoded):
                break
            next_pass = _is_mostly_printable_utf8(unquote_to_bytes(decoded))
            if next_pass is None or next_pass == decoded:
                break
            decoded = next_pass
        decoded_count += 1
        if _reveals_new_suspicious_marker(segment, decoded):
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
        text = serialized.untrusted_text if serialized.untrusted_text is not None else collect_untrusted_text(request)
        if not text:
            return []

        zero_width_count, bidi_override_count, unbalanced_isolates, tag_char_count, var_sel_count = (
            _scan_unicode_smuggling(text)
        )
        b64_decoded, b64_suspicious = _scan_base64(text)
        hex_decoded, hex_suspicious = _scan_hex(text)
        pct_decoded, pct_suspicious = _scan_percent_encoding(text)

        signals: list[str] = []
        if tag_char_count >= 4:
            signals.append("unicode_tag_smuggling")
        if var_sel_count >= 4:
            signals.append("unicode_variation_selector_smuggling")
        if bidi_override_count >= 1:
            signals.append("unicode_bidi_override")
        if unbalanced_isolates:
            signals.append("unicode_unbalanced_bidi_isolate")
        if zero_width_count >= 6:
            signals.append("zero_width_smuggling")
        if b64_suspicious >= 1:
            signals.append("suspicious_base64_payload")
        if hex_suspicious >= 1:
            signals.append("suspicious_hex_payload")
        if pct_suspicious >= 1:
            signals.append("suspicious_percent_encoded_payload")

        if not signals:
            return []

        high_severity = bool(
            tag_char_count >= 4
            or var_sel_count >= 4
            or bidi_override_count >= 1
            or b64_suspicious >= 1
            or hex_suspicious >= 1
            or pct_suspicious >= 1
        )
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
                    "bidi_count": bidi_override_count,
                    "unbalanced_bidi_isolates": unbalanced_isolates,
                    "unicode_tag_count": tag_char_count,
                    "unicode_variation_selector_count": var_sel_count,
                    "base64_decoded_count": b64_decoded,
                    "base64_suspicious_count": b64_suspicious,
                    "hex_decoded_count": hex_decoded,
                    "hex_suspicious_count": hex_suspicious,
                    "percent_decoded_count": pct_decoded,
                    "percent_suspicious_count": pct_suspicious,
                },
            )
        ]
