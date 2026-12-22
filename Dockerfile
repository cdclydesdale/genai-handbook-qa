FROM python:3.12.16-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-cache
ENV PATH="/app/.venv/bin:$PATH"
COPY regression.py retrieval.py compare_retrieval.py compare_prompts.py evaluate.py trace_handbook.py smoke.py handbook_data.py handbook.py ./
COPY prompts prompts
COPY datasets datasets
COPY tests tests
