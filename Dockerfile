# Mortgage Decision Explainer: container for Hugging Face Spaces (or any Docker host).
# Installs exactly the versions pinned in uv.lock (main dependencies only: no notebook
# tooling, no PyTorch), copies the saved artifacts, and serves the app. No training here.
FROM python:3.13-slim

# XGBoost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

# Hugging Face Spaces runs containers as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/home/user/app/.venv/bin:$PATH MPLCONFIGDIR=/tmp/mpl
WORKDIR /home/user/app

COPY --chown=user pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --chown=user src ./src
COPY --chown=user artifacts ./artifacts
COPY --chown=user static ./static
COPY --chown=user server.py ./

EXPOSE 7860
# Hosts such as Render set $PORT; fall back to 7860 (Hugging Face Spaces / local Docker).
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}"]
