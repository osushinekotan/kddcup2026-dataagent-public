FROM --platform=linux/amd64 python:3.12-slim

ARG SUBMISSION_EXP
ARG DATAAGENT_EMBEDDING_MODEL_ID=intfloat/multilingual-e5-small
ARG DATAAGENT_EMBEDDING_MODEL_PATH=/opt/dataagent-models/embedding

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    SUBMISSION_EXP=${SUBMISSION_EXP} \
    DATAAGENT_EMBEDDING_MODEL_ID=${DATAAGENT_EMBEDDING_MODEL_ID} \
    DATAAGENT_EMBEDDING_MODEL_PATH=${DATAAGENT_EMBEDDING_MODEL_PATH} \
    PATH=/opt/venv/bin:$PATH

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['DATAAGENT_EMBEDDING_MODEL_ID']).save_pretrained(os.environ['DATAAGENT_EMBEDDING_MODEL_PATH'])"

COPY . .
RUN uv sync --frozen --no-dev
RUN chmod +x scripts/submission_entrypoint.sh

ENTRYPOINT ["scripts/submission_entrypoint.sh"]
