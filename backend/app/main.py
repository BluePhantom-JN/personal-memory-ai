"""Mother AI FastAPI entrypoint."""

from fastapi import FastAPI

from app.api.v1 import conversations, health, memories
from app.core.config import get_settings
from app.core.logging import setup_logging

settings = get_settings()
setup_logging(settings.log_level)

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Private, local-first multilingual conversational memory AI.",
)

app.include_router(health.router, prefix=settings.api_v1_prefix)
app.include_router(conversations.router, prefix=settings.api_v1_prefix)
app.include_router(memories.router, prefix=settings.api_v1_prefix)


@app.get("/")
def root() -> dict:
    return {
        "app": settings.app_name,
        "version": "0.1.0",
        "health": f"{settings.api_v1_prefix}/health",
    }
