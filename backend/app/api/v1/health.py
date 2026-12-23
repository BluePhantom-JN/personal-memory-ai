"""Health check endpoint verifying API and optional local service connectivity."""

from fastapi import APIRouter
import httpx
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from app.core.config import get_settings

router = APIRouter(tags=["health"])


def _check_mongodb(uri: str) -> dict:
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=1500)
        client.admin.command("ping")
        client.close()
        return {"status": "ok"}
    except PyMongoError as exc:
        return {"status": "unavailable", "detail": str(exc)}


def _check_qdrant(url: str) -> dict:
    try:
        response = httpx.get(f"{url.rstrip('/')}/healthz", timeout=1.5)
        if response.status_code == 200:
            return {"status": "ok"}
        return {"status": "degraded", "http_status": response.status_code}
    except httpx.HTTPError as exc:
        return {"status": "unavailable", "detail": str(exc)}


@router.get("/health")
def health_check() -> dict:
    settings = get_settings()
    mongo = _check_mongodb(settings.mongodb_uri)
    qdrant = _check_qdrant(settings.qdrant_url)
    overall = "ok" if mongo["status"] == "ok" and qdrant["status"] == "ok" else "degraded"
    return {
        "status": overall,
        "app": settings.app_name,
        "env": settings.app_env,
        "services": {
            "mongodb": mongo,
            "qdrant": qdrant,
        },
    }
