"""Ephemeral loopback Granian server and Playwright browser fixtures for E2E smoke tests."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from collections.abc import Generator, Iterator
from pathlib import Path

import httpx2
import pytest
from playwright.sync_api import Browser, Page, sync_playwright


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session")
def live_docs_server() -> Iterator[str]:
    """Serve the AGIA FastAPI app on an ephemeral 127.0.0.1 port via Granian."""
    port = _free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["AGIA_API_HOST"] = "127.0.0.1"
    env["AGIA_API_PORT"] = str(port)
    env["AGIA_API_DOCS_ENABLED"] = "true"
    env["AGIA_API_MOUNT_MCP"] = "false"

    launcher = (
        "from granian import Granian; "
        f"Granian('agia.api.app:create_app', address='127.0.0.1', port={port}, interface='asgi', factory=True).serve()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", launcher],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    deadline = time.monotonic() + 15.0
    ready = False
    try:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                msg = f"Granian exited early ({proc.returncode}): stdout={out!r} stderr={err!r}"
                raise RuntimeError(msg)
            try:
                resp = httpx2.get(f"{base_url}/healthz", timeout=1.0)
                if resp.status_code == 200:
                    ready = True
                    break
            except httpx2.HTTPError:
                time.sleep(0.1)
        if not ready:
            msg = f"Timed out waiting for AGIA server at {base_url}/healthz"
            raise RuntimeError(msg)
        yield base_url
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


@pytest.fixture(scope="session")
def chromium_browser() -> Iterator[Browser]:
    """Launch a single headless Chromium browser instance for the E2E session."""
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            yield browser
        finally:
            browser.close()


_FAILED_KEY = pytest.StashKey[bool]()


@pytest.fixture
def page(chromium_browser: Browser, request: pytest.FixtureRequest) -> Iterator[Page]:
    """Provide an isolated browser context/page, saving trace and screenshot on failure."""
    context = chromium_browser.new_context(viewport={"width": 1440, "height": 900})
    context.tracing.start(screenshots=True, snapshots=True)
    current_page = context.new_page()
    try:
        yield current_page
    finally:
        failed = request.node.stash.get(_FAILED_KEY, False)
        if failed:
            out_dir = Path(".cache/playwright") / request.node.name
            out_dir.mkdir(parents=True, exist_ok=True)
            current_page.screenshot(path=str(out_dir / "failure.png"), full_page=True)
            context.tracing.stop(path=str(out_dir / "trace.zip"))
        else:
            context.tracing.stop()
        context.close()


@pytest.hookimpl(tryfirst=True, wrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
    call: pytest.CallInfo[object],
) -> Generator[None, pytest.TestReport, pytest.TestReport]:
    """Attach call outcome onto the pytest node so the page fixture retains traces only on failure."""
    report = yield
    if call.when == "call":
        item.stash[_FAILED_KEY] = report.failed
    return report
