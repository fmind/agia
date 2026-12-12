# syntax=docker/dockerfile:1
# check=error=true
# Docs: https://docs.docker.com/reference/dockerfile/
FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS build
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV UV_PYTHON_INSTALL_DIR=/python
ENV UV_PYTHON_PREFERENCE=only-managed
WORKDIR /app
COPY --from=ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af /uv /bin/
# Install pinned standalone Python 3.14 and strip vendored pip/setuptools, headers, and docs.
RUN --mount=type=cache,target=/root/.cache/uv \
  uv python install 3.14.10 \
  && rm -rf /python/*/lib/python*/site-packages /python/*/lib/python*/ensurepip /python/*/include /python/*/share
ENV UV_PYTHON_DOWNLOADS=never
RUN --mount=type=cache,target=/root/.cache/uv \
  --mount=type=bind,source=uv.lock,target=uv.lock \
  --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
  uv sync --locked --no-install-project --no-dev --extra api --extra mcp --extra telemetry
COPY . /app
RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --locked --no-dev --no-editable --extra api --extra mcp --extra telemetry

# Distroless cc-debian13 provides libgcc_s.so.1 required by uv standalone Python plus CA certs and UID 65532.
FROM gcr.io/distroless/cc-debian13:nonroot@sha256:147226966a55b5d45e282d5c504872f2b0abcc2ef2a3a7eba44f8e175f872bdd
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HOST=0.0.0.0
ENV PORT=8080
ENV AGIA_API_DOCS_ENABLED=false
WORKDIR /app
# Root-owned: the runtime nonroot user can read and execute the interpreter and venv but never rewrite them.
COPY --from=build /python /python
COPY --from=build /app/.venv /app/.venv
USER 65532:65532
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/healthz', timeout=2)"]
ENTRYPOINT ["agia", "serve"]
