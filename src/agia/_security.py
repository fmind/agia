"""Shared internal security primitives: IP/SSRF parsing, URI checks, URL extraction, MIME sniffing, secret regexes."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

PRIVATE_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
    }
)
CLOUD_METADATA_HOSTS: frozenset[str] = frozenset(
    {
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
    }
)
NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
NAT64_LOCAL_PREFIX = ipaddress.IPv6Network("64:ff9b:1::/48")
URI_UNSAFE_RE = re.compile(r"[\\\x00-\x20\x7f]")
RFC_HOSTNAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*$")
URL_RE = re.compile(
    r"https?:[/\\]{2}(?:[^\s<>\"'()\[\]|;&`/?#@]*@)?"
    r"(?:\[[0-9A-Za-z:._%-]+\](?::\d+)?|[^\s<>\"'()\[\]|;&`/?#]+)"
    r"(?:[/?#][^\s<>\"'()\[\]|;`]*)?",
    re.IGNORECASE,
)
_URL_SCHEME_SEP_RE = re.compile(r"https?:([/\\]{2})", re.IGNORECASE)

SNIFFABLE_MIMES: frozenset[str] = frozenset(
    {
        "application/pdf",
        "image/png",
        "image/jpeg",
        "image/gif",
        "image/webp",
        "image/bmp",
        "image/tiff",
    }
)

PRIVATE_KEY_HEADER_PATTERN = re.compile(r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----")
PRIVATE_KEY_CLOSED_PATTERN = re.compile(
    r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----[\s\S]{0,8192}?-----END\s+[A-Z0-9 ]*PRIVATE KEY-----"
)
PRIVATE_KEY_UNCLOSED_PATTERN = re.compile(r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----[\s\S]{0,8192}")
SECRET_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?:AIza[0-9A-Za-z_-]{35}|ghp_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{20,}|"
    r"A(?:K|S)IA[0-9A-Z]{16}|sk-(?:proj-|svcacct-|ant-[A-Za-z0-9_-]+-)?[A-Za-z0-9_-]{20,}|"
    r"xox[baprs]-[0-9A-Za-z-]{10,})(?![A-Za-z0-9_-])"
)


def normalize_host(host: str) -> str:
    """Normalize a hostname or bracketed IP literal for allowlist or SSRF comparisons."""
    return host.strip().strip("[]").split("%", 1)[0].rstrip(".").lower()


def _parse_ipv4_part(part: str) -> int | None:
    if not part:
        return None
    base = 16 if part.startswith(("0x", "0X")) else (8 if len(part) > 1 and part.startswith("0") else 10)
    try:
        val = int(part, base)
    except ValueError:
        return None
    return val if val >= 0 else None


def parse_noncanonical_ipv4(host: str) -> ipaddress.IPv4Address | None:
    """Parse hex/octal/integer/shorthand IPv4 literals accepted by POSIX `inet_aton`."""
    parts = host.split(".")
    if not (1 <= len(parts) <= 4):
        return None
    nums: list[int] = []
    for part in parts:
        val = _parse_ipv4_part(part)
        if val is None:
            return None
        nums.append(val)
    max_last = (1 << (8 * (5 - len(nums)))) - 1
    if any(n > 0xFF for n in nums[:-1]) or nums[-1] > max_last:
        return None
    addr = nums[-1]
    for idx, octet in enumerate(nums[:-1]):
        addr |= octet << (24 - 8 * idx)
    return ipaddress.IPv4Address(addr)


def _unwrap_ip(normalized: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address | None
    try:
        ip = ipaddress.ip_address(normalized)
    except ValueError:
        ip = parse_noncanonical_ipv4(normalized)
    if ip is None:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        if ip in NAT64_PREFIX or ip in NAT64_LOCAL_PREFIX:
            return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip


def is_private_or_metadata_hostname(host: str) -> bool:
    """Return True if a hostname or IP literal targets loopback, private, link-local, CGNAT, NAT64, or metadata."""
    normalized = normalize_host(host)
    if not normalized:
        return True
    if normalized in PRIVATE_METADATA_HOSTS or normalized.endswith((".internal", ".local", ".localhost")):
        return True
    ip = _unwrap_ip(normalized)
    if ip is None:
        return False
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def is_cloud_metadata_host(host: str) -> bool:
    """Return True if a hostname or IP literal targets a cloud instance metadata endpoint."""
    normalized = normalize_host(host)
    if normalized in CLOUD_METADATA_HOSTS:
        return True
    ip = _unwrap_ip(normalized)
    if ip is None:
        return False
    return ip.is_link_local or str(ip) in {"100.100.100.200", "fd00:ec2::254"}


def is_valid_public_hostname(host: str) -> bool:
    """Return True if a hostname is a valid RFC hostname or IP address literal."""
    normalized = host.strip().strip("[]").rstrip(".").lower()
    if not normalized or len(normalized) > 253:
        return False
    if RFC_HOSTNAME_RE.fullmatch(normalized):
        return True
    try:
        ipaddress.ip_address(normalized)
    except ValueError:
        return False
    return True


def validate_https_attachment_uri(uri: str) -> str:
    """Validate an HTTPS attachment URI against scheme, userinfo, parser-differential, and SSRF rules.

    Returns the normalized lowercase hostname or raises `ValueError`.
    """
    if URI_UNSAFE_RE.search(uri):
        msg = "Attachment 'uri' must not contain backslashes, whitespace, or control characters"
        raise ValueError(msg)
    parsed = urlparse(uri)
    if parsed.scheme.lower() == "gs":
        msg = "gs:// URIs are not supported by the Decisions API; use inline base64 data or HTTPS URI"
        raise ValueError(msg)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        msg = "Attachment 'uri' must be a valid https:// URL with a non-empty hostname"
        raise ValueError(msg)
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        msg = "Attachment 'uri' must not include embedded credentials (userinfo)"
        raise ValueError(msg)
    if not is_valid_public_hostname(parsed.hostname):
        msg = "Attachment 'uri' contains an invalid hostname"
        raise ValueError(msg)
    if is_private_or_metadata_hostname(parsed.hostname):
        msg = "Attachment 'uri' must not target loopback, private, link-local, or metadata hosts"
        raise ValueError(msg)
    return parsed.hostname.rstrip(".").lower()


def extract_urls(text: str) -> list[str]:
    """Extract candidate HTTP(S) URLs from untrusted text."""
    return URL_RE.findall(text)


def authority_has_backslash(raw_url: str) -> bool:
    """Return True if a URL uses backslashes in its scheme separator or authority component."""
    scheme_match = _URL_SCHEME_SEP_RE.match(raw_url)
    if scheme_match is None:
        return False
    if "\\" in scheme_match.group(1):
        return True
    rest = raw_url[scheme_match.end() :]
    authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    return "\\" in authority


def safe_urlparse(raw_url: str) -> tuple[str | None, bool, str]:
    """Parse a URL safely without raising on malformed IPv6 brackets; returns `(host, has_userinfo, query)`."""
    cleaned = raw_url.rstrip(".,;:!?\"'")
    if cleaned.endswith("]") and "[" not in cleaned:
        cleaned = cleaned[:-1]
    try:
        parsed = urlparse(cleaned)
        host = parsed.hostname
        has_userinfo = "@" in parsed.netloc or parsed.username is not None or parsed.password is not None
    except ValueError:
        return None, False, ""
    return host, has_userinfo, parsed.query


def sniff_mime_type(raw_bytes: bytes) -> str | None:
    """Sniff supported image and PDF MIME types from leading magic bytes."""
    if raw_bytes.startswith(b"%PDF-"):
        return "application/pdf"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith(b"BM"):
        return "image/bmp"
    if raw_bytes.startswith((b"II*\x00", b"MM\x00*")):
        return "image/tiff"
    return None
