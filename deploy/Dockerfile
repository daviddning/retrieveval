# RetriEval MCP server image.
# Builds the pinned docs corpus + dense index at image build time, then
# serves the MCP tools over streamable HTTP on :8765.
# Set RETRIEVEVAL_MCP_KEYS to require bearer auth (comma-separated tokens).
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN pip install --no-cache-dir uv && uv sync --no-dev

# Pinned corpus (k8s website snapshot) + chunks + dense index (CPU, ~20 min)
RUN uv run python -m retrieveval.ingest.fetch \
    && uv run python -m retrieveval.ingest.chunk \
    && uv run python -m retrieveval.retrieval dense --build

ENV RETRIEVEVAL_MCP_KEYS=""
EXPOSE 8765
CMD ["uv", "run", "python", "-m", "retrieveval.mcp.server", "--host", "0.0.0.0", "--port", "8765"]
