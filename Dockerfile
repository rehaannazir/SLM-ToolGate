# SLM-ToolGate / ToolGuard V3 local container image.
# The image is source-only + code/config metadata; frozen data, models, and
# result artifacts are mounted read-only at runtime and are not baked in.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    SLM_TOOLGATE_PROFILE=local_demo

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system toolgate \
    && useradd --system --gid toolgate --create-home --home-dir /home/toolgate toolgate

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY artifacts/manifest.json artifacts/manifest.json
COPY artifacts/model_registry ./artifacts/model_registry
COPY scripts ./scripts
COPY .streamlit ./.streamlit
COPY app.py ./

RUN python -m pip install --no-cache-dir -r requirements.txt \
    && mkdir -p /app/data /app/models /app/results /app/artifacts/monitoring \
    && chown -R toolgate:toolgate /app

USER toolgate

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python scripts/healthcheck.py --url http://127.0.0.1:8501/_stcore/health --timeout 4

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
