"""Keep tests away from the developer's .env, live databases, and real curated voice clips."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

import yaml

_REAL_REGISTRY = Path(__file__).resolve().parents[1] / "app" / "core" / "personas.yaml"
_SANDBOX = tempfile.TemporaryDirectory(prefix="mother_ai_tests_")


def _sandbox_registry() -> Path:
    """Copy the real registry, but point every data folder at an empty temporary one."""
    data = yaml.safe_load(_REAL_REGISTRY.read_text(encoding="utf-8"))
    for persona_id, entry in data["personas"].items():
        for field in ("curated_dir", "voice_output_dir", "voice_reference_dir"):
            entry[field] = str(Path(_SANDBOX.name) / persona_id / field)
    target = Path(_SANDBOX.name) / "personas.yaml"
    target.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return target


# Set before any test imports app.main, which reads the settings on import.
os.environ["PERSONAS_CONFIG_PATH"] = str(_sandbox_registry())
# Child processes read the real .env, whose cutoffs fit bge_m3 and not the test embedder.
os.environ["RETRIEVAL_RELEVANT_DENSE_SCORE"] = "0"
os.environ["RETRIEVAL_RELEVANT_SPARSE_SCORE"] = "0"

from app.core.config import Settings  # noqa: E402

Settings.model_config["env_file"] = None
