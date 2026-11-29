FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[stack]"
RUN useradd --create-home vibra && mkdir /models && chown vibra /models
USER vibra
