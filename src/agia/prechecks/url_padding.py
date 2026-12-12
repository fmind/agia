"""Deterministic >40 URL extraction and padding-evasion pre-check."""

from __future__ import annotations

import re

from agia._security import authority_has_backslash, extract_urls, is_private_or_metadata_hostname, safe_urlparse
from agia.models import GuardRequest, Verdict
from agia.prechecks import PreCheckFinding, collect_untrusted_text
from agia.serializer import SerializedInput

MODEL_ARMOR_URL_CAP = 40
EXCESSIVE_URL_BLOCK_THRESHOLD = 100
PADDING_RUN_THRESHOLD = 4_000

_PADDING_RUN_RE = re.compile(rf"(?:[ \t]{{{PADDING_RUN_THRESHOLD},}}|(?:\r?\n){{400,}})")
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


def _has_suspicious_url_traits(urls: list[str]) -> tuple[list[str], set[str]]:
    traits: set[str] = set()
    unique_hosts: set[str] = set()
    for raw_url in urls:
        if authority_has_backslash(raw_url):
            traits.add("backslash_authority_smuggling")
        host, has_userinfo, query = safe_urlparse(raw_url)
        if host is None:
            traits.add("malformed_url")
            continue
        unique_hosts.add(host)
        if has_userinfo:
            traits.add("userinfo_in_url")
        if is_private_or_metadata_hostname(host):
            traits.add("private_or_metadata_host")
        if query:
            query_keys = {part.split("=", 1)[0].lower() for part in query.split("&") if part}
            if query_keys & _SUSPICIOUS_QUERY_KEYS:
                traits.add("suspicious_exfil_query_param")
    return sorted(traits), unique_hosts


class UrlPaddingPreCheck:
    """Detects >40 URL flooding and whitespace padding evasion (closing legacy 40-URL and 256-URL gateway caps)."""

    name: str = "url_padding"

    def run(self, request: GuardRequest, serialized: SerializedInput) -> list[PreCheckFinding]:
        """Extract all URLs and check for >40 URL flooding or whitespace padding evasion."""
        text = serialized.untrusted_text if serialized.untrusted_text is not None else collect_untrusted_text(request)
        if not text:
            return []

        urls = extract_urls(text)
        url_count = len(urls)
        has_padding = bool(_PADDING_RUN_RE.search(text))
        suspicious_traits, unique_hosts = _has_suspicious_url_traits(urls) if url_count > 0 else ([], set())

        signals: list[str] = []
        if url_count > MODEL_ARMOR_URL_CAP:
            signals.append("url_count_exceeds_40")
        if has_padding:
            signals.append("whitespace_padding_evasion")
        if url_count > MODEL_ARMOR_URL_CAP and suspicious_traits:
            signals.extend(suspicious_traits)

        if not signals:
            return []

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
