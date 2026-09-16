# Container for Cloud Run.
#
# Code only. The corpus (about 340 MB of play-by-play and friends) changes
# every day and lives in this report's own private bucket, mounted at /gcs. Not
# the Guardians bucket: that one is publicly readable, and a report stored in it
# would be reachable without the token.
#
# The mount is also what makes the odds logs durable. Cloud Run's filesystem
# does not survive the request that wrote to it, and the credit guardrails --
# one pull per window, the monthly cap -- are only as good as the pull log
# they read. Written to the container, that log would reset on every cold
# start and the budget with it.

FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir .

COPY scripts/ ./scripts/

ENV DATA_DIR=/gcs/data \
    RAW_ARCHIVE_DIR=/gcs/data/raw \
    OUTPUT_DIR=/gcs/out

EXPOSE 8080

CMD ["python", "-m", "browns_report.cli", "serve"]
