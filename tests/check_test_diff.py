"""Audit git diff for test-weakening signals and verify branch coverage on changed lines."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

_PY_BAD = re.compile(r"pragma:\s*no cover|#\s*(?:type|ty):\s*ignore\b")
_TEST_BAD = re.compile(r"(?:\.|@)skip(?:if|If|Unless)?\b|\bxfail\b|mark\.wip\b|#\s*noqa\b")
_TOML_BAD = re.compile(
    r"\b(?:fail_under|filterwarnings|deselect|omit|exclude_also)\b|ty-baseline\.json|--update-baseline"
)
_ASSERT_RE = re.compile(r"^\s*assert\b")
_MATCH_RE = re.compile(r"\bmatch=")
_MISE_BASE_ENV = "usage" + "_base"


def _pick_base() -> str:
    if arg := (os.environ.get(_MISE_BASE_ENV, "") or os.environ.get("USAGE_BASE", "")).strip():
        return arg
    if len(sys.argv) > 1 and sys.argv[1].strip():
        return sys.argv[1].strip()
    if gh_base := os.environ.get("GITHUB_BASE_REF", "").strip():
        return f"origin/{gh_base}"
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "origin/main"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if probe.returncode == 0:
        return "origin/main"
    return "HEAD"


def _record_added_line(cur_file: str, body: str, counts: dict[str, list[int]], hits: list[str]) -> None:
    if cur_file.startswith("tests/"):
        c = counts.setdefault(cur_file, [0, 0, 0, 0])
        c[1] += bool(_ASSERT_RE.search(body))
        c[3] += bool(_MATCH_RE.search(body))
    if cur_file == "pyproject.toml":
        if _TOML_BAD.search(body):
            hits.append(f"{cur_file}: +{body.strip()}")
    elif _PY_BAD.search(body) or (cur_file.startswith("tests/") and _TEST_BAD.search(body)):
        hits.append(f"{cur_file}: +{body.strip()}")


def _scan_diff(diff_text: str) -> list[str]:
    hits: list[str] = []
    counts: dict[str, list[int]] = {}
    cur_old, cur_file, in_hunk = "", "", False
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            cur_old, cur_file, in_hunk = "", "", False
        elif not in_hunk and line.startswith("--- "):
            cur_old = line[6:] if line.startswith("--- a/") else ""
        elif not in_hunk and line.startswith("+++ "):
            cur_file = cur_old if line == "+++ /dev/null" else (line[6:] if line.startswith("+++ b/") else line[4:])
        elif line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and line.startswith("-") and cur_file.startswith("tests/"):
            c = counts.setdefault(cur_file, [0, 0, 0, 0])
            c[0] += bool(_ASSERT_RE.search(line[1:]))
            c[2] += bool(_MATCH_RE.search(line[1:]))
        elif in_hunk and line.startswith("+"):
            _record_added_line(cur_file, line[1:], counts, hits)

    for path, (rem_a, add_a, rem_m, add_m) in counts.items():
        if rem_a > add_a:
            hits.append(f"{path}: net assert drop ({rem_a} removed, {add_a} added)")
        if rem_m > add_m:
            hits.append(f"{path}: net match= drop ({rem_m} removed, {add_m} added)")
    return hits


def _scan_untracked() -> list[str]:
    hits: list[str] = []
    untracked = subprocess.run(
        ["git", "ls-files", "-z", "-o", "--exclude-standard", "--", "*.py"],
        capture_output=True,
        check=True,
    ).stdout
    for raw in filter(None, untracked.split(b"\0")):
        rel = raw.decode("utf-8", errors="replace")
        for idx, text in enumerate(Path(rel).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if _PY_BAD.search(text) or (rel.startswith("tests/") and _TEST_BAD.search(text)):
                hits.append(f"{rel}:{idx}: {text.strip()}")
    return hits


def main() -> int:
    """Run test-weakening audit and diff-cover branch coverage check."""
    base = _pick_base()
    mb = subprocess.run(["git", "merge-base", base, "HEAD"], capture_output=True, text=True, check=False)
    diff_ref = mb.stdout.strip() if mb.returncode == 0 and mb.stdout.strip() else base
    diff = subprocess.run(
        [
            "git",
            "-c",
            "diff.mnemonicprefix=false",
            "-c",
            "diff.noprefix=false",
            "diff",
            "-U0",
            diff_ref,
            "--",
            "*.py",
            "pyproject.toml",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    hits = _scan_diff(diff) + _scan_untracked()

    Path(".cache").mkdir(exist_ok=True)
    fail_under = os.environ.get("DIFF_COVER_FAIL_UNDER", "90")
    pytest_rc = subprocess.run(
        [
            "uv",
            "run",
            "--locked",
            "--all-extras",
            "pytest",
            "-m",
            "not integration and not e2e and not sdk_contracts",
            "--cov",
            "--cov-report=xml:.cache/coverage.xml",
        ],
        check=False,
    ).returncode
    cov_rc = (
        0
        if pytest_rc
        else subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--all-extras",
                "diff-cover",
                ".cache/coverage.xml",
                "--branch-coverage",
                f"--compare-branch={base}",
                "--include-untracked",
                "--format",
                "markdown:.cache/diff-cover.md",
                f"--fail-under={fail_under}",
            ],
            check=False,
        ).returncode
    )
    if hits:
        sys.stderr.write("Test-weakening signals found:\n" + "\n".join(f"  - {h}" for h in hits) + "\n")
    return 1 if (hits or pytest_rc or cov_rc) else 0


if __name__ == "__main__":
    raise SystemExit(main())
