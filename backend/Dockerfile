# FastAPI backend with CPU BGE-M3 embeddings.
# Personal data, models and .env are never copied in; docker-compose.yml mounts or passes them.
FROM python:3.10-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Same layout as the repository, because relative paths in .env and personas.yaml start at its root
WORKDIR /app
ENV PYTHONPATH=/app/backend \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# "+cpu" exists only on the PyTorch index, so pip cannot pick the multi-GB CUDA build from PyPI
RUN pip install --no-cache-dir torch==2.14.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu

COPY requirements-core.txt requirements-docker.txt ./backend/
RUN pip install --no-cache-dir -r backend/requirements-docker.txt

COPY app ./backend/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "8000"]
