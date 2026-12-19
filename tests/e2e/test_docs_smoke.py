"""Real-browser Playwright smoke tests verifying /docs (Swagger UI) and /redoc CSP & rendering."""

from __future__ import annotations

from urllib.parse import urlparse

import pytest
from playwright.sync_api import ConsoleMessage, Page, Response, expect

_EXPECTED_DOCS_CSP_HOSTS = frozenset(
    {
        "cdn.jsdelivr.net",
        "fonts.googleapis.com",
        "fonts.gstatic.com",
        "fastapi.tiangolo.com",
        "cdn.redoc.ly",
    }
)


def _csp_hosts(csp: str) -> set[str]:
    hosts: set[str] = set()
    for token in csp.replace(";", " ").split():
        if token.startswith("https://"):
            host = urlparse(token).hostname
            if host:
                hosts.add(host)
    return hosts


def _is_csp_console_error(msg: ConsoleMessage) -> bool:
    text = msg.text.lower()
    return "content security policy" in text or "csp" in text


@pytest.mark.e2e
def test_swagger_docs_renders_and_executes_healthz_without_csp_errors(page: Page, live_docs_server: str) -> None:
    """Swagger UI at /docs loads cleanly under _DOCS_CSP and executes GET /healthz."""
    page_errors: list[str] = []
    csp_errors: list[str] = []
    failed_responses: list[str] = []

    page.set_viewport_size({"width": 1440, "height": 900})
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", lambda msg: csp_errors.append(msg.text) if _is_csp_console_error(msg) else None)

    def _track_response(resp: Response) -> None:
        if resp.status >= 400 and not resp.url.endswith("/favicon.ico"):
            failed_responses.append(f"{resp.status} {resp.url}")

    page.on("response", _track_response)

    response = page.goto(f"{live_docs_server}/docs", wait_until="networkidle")
    assert response is not None
    assert response.status == 200
    assert _csp_hosts(response.headers.get("content-security-policy") or "") == _EXPECTED_DOCS_CSP_HOSTS

    # Swagger UI renders the OpenAPI title and core routes.
    expect(page.locator(".swagger-ui .title")).to_contain_text("AGIA")
    expect(page.locator(".swagger-ui")).to_contain_text("/v1/evaluate")
    expect(page.locator(".swagger-ui")).to_contain_text("/healthz")

    # No horizontal overflow on desktop viewport.
    overflow = page.evaluate("() => document.documentElement.scrollWidth > window.innerWidth")
    assert overflow is False

    # Expand GET /healthz, click Try it out -> Execute, and verify live 200 JSON response.
    healthz_op = page.locator(".opblock", has_text="/healthz").first
    healthz_op.locator(".opblock-summary-control").click()
    healthz_op.get_by_role("button", name="Try it out").click()
    healthz_op.get_by_role("button", name="Execute").click()
    expect(healthz_op.locator(".live-responses-table")).to_contain_text("200")
    expect(healthz_op.locator(".live-responses-table")).to_contain_text('"status": "ok"')

    assert page_errors == []
    assert csp_errors == []
    assert failed_responses == []


@pytest.mark.e2e
def test_redoc_renders_and_search_worker_runs_without_csp_errors(page: Page, live_docs_server: str) -> None:
    """ReDoc at /redoc renders Google Fonts and executes its blob: search Web Worker cleanly."""
    page_errors: list[str] = []
    csp_errors: list[str] = []
    failed_responses: list[str] = []

    page.set_viewport_size({"width": 1440, "height": 900})
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", lambda msg: csp_errors.append(msg.text) if _is_csp_console_error(msg) else None)

    def _track_response(resp: Response) -> None:
        if resp.status >= 400 and not resp.url.endswith("/favicon.ico"):
            failed_responses.append(f"{resp.status} {resp.url}")

    page.on("response", _track_response)

    response = page.goto(f"{live_docs_server}/redoc", wait_until="networkidle")
    assert response is not None
    assert response.status == 200
    csp = response.headers.get("content-security-policy") or ""
    assert _csp_hosts(csp) == _EXPECTED_DOCS_CSP_HOSTS
    assert "worker-src 'self' blob:" in csp

    # ReDoc renders OpenAPI schema title and endpoints.
    expect(page.locator("h1").first).to_contain_text("AGIA")
    expect(page.locator("body")).to_contain_text("/v1/evaluate")
    expect(page.locator("body")).to_contain_text("/healthz")

    # Exercise ReDoc's blob: Web Worker search input.
    search_input = page.locator('input[placeholder="Search..."]')
    expect(search_input).to_be_visible()
    search_input.fill("healthz")
    expect(page.locator('[data-role="search:results"]')).to_contain_text("Liveness probe")

    # API JSON endpoints still enforce strict default-src 'none'.
    api_resp = page.request.get(f"{live_docs_server}/healthz")
    assert api_resp.status == 200
    assert api_resp.headers.get("content-security-policy") == "default-src 'none'"

    assert page_errors == []
    assert csp_errors == []
    assert failed_responses == []
