"""CLI & helper to load curated JSONL files into MongoDB and Qdrant."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm

from app.core.config import Settings, get_settings
from app.core.personas import get_persona_registry, settings_for_persona
from app.ingestion.dataset_validator import load_jsonl
from app.memory.memory_manager import MemoryManager

CONVERSATION_FILES = ("conversations.jsonl", "whatsapp_conversations.jsonl")
SEGMENT_FILES = ("speaker_segments.jsonl", "whatsapp_segments.jsonl")
MEMORY_FILES = ("memories.jsonl",)
OBSERVATION_FILES = ("personality_observations.jsonl",)


def _dedupe_by_key(
    rows: list[dict[str, Any]], key_field: str
) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        key = row.get(key_field)
        if not key:
            continue
        key_str = str(key)
        if key_str not in seen:
            order.append(key_str)
        seen[key_str] = row
    return [seen[k] for k in order]


def _check_conversation_sources(segments: list[dict[str, Any]]) -> None:
    """Stop when two recordings share a conversation_id; deduping would silently drop turns."""
    sources: dict[str, str] = {}
    for seg in segments:
        cid, source = seg.get("conversation_id"), seg.get("source_file")
        if cid and source and sources.setdefault(str(cid), source) != source:
            raise ValueError(
                f"conversation_id '{cid}' is used by different source files. "
                "Re-export with `python -m app.ingestion.transcript_exporter --overwrite`."
            )


def _infer_language(segments: list[dict[str, Any]]) -> str:
    langs = {
        str(seg.get("language"))
        for seg in segments
        if seg.get("language") and seg.get("language") != "unknown"
    }
    if "ta-en" in langs or ({"ta", "en"} <= langs):
        return "ta-en"
    if "ta" in langs:
        return "ta"
    if "en" in langs:
        return "en"
    return "unknown"


def _synthesize_conversation(
    conversation_id: str, segments: list[dict[str, Any]]
) -> dict[str, Any]:
    speakers = list(
        dict.fromkeys(str(seg["speaker"]) for seg in segments if seg.get("speaker"))
    )
    source_type = next(
        (str(seg["source_type"]) for seg in segments if seg.get("source_type")),
        "unknown",
    )
    source_file = next(
        (str(seg["source_file"]) for seg in segments if seg.get("source_file")),
        "",
    )
    date = next((seg.get("date") for seg in segments if seg.get("date")), None)
    return {
        "conversation_id": conversation_id,
        "source_file": source_file,
        "source_type": source_type,
        "language": _infer_language(segments),
        "date": date,
        "speakers": speakers,
        "message_count": len(segments),
        "verified": bool(segments) and all(seg.get("verified") is True for seg in segments),
    }


def load_curated_dataset(
    curated_dir: Path,
    *,
    show_progress: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Load curated JSONL files, skipping missing files and synthesizing missing metadata."""
    raw_conversations: list[dict[str, Any]] = []
    raw_segments: list[dict[str, Any]] = []
    raw_memories: list[dict[str, Any]] = []
    raw_observations: list[dict[str, Any]] = []

    file_groups: tuple[tuple[tuple[str, ...], list[dict[str, Any]]], ...] = (
        (CONVERSATION_FILES, raw_conversations),
        (SEGMENT_FILES, raw_segments),
        (MEMORY_FILES, raw_memories),
        (OBSERVATION_FILES, raw_observations),
    )
    existing_files: list[tuple[Path, list[dict[str, Any]]]] = [
        (curated_dir / filename, bucket)
        for filenames, bucket in file_groups
        for filename in filenames
        if (curated_dir / filename).exists()
    ]

    with tqdm(
        existing_files,
        desc="Loading curated JSONL files",
        unit="file",
        dynamic_ncols=True,
        disable=not show_progress,
    ) as pbar:
        for path, bucket in pbar:
            pbar.set_postfix(file=path.name, refresh=False)
            bucket.extend(load_jsonl(path, show_progress=show_progress))

    conversations = _dedupe_by_key(raw_conversations, "conversation_id")
    _check_conversation_sources(raw_segments)
    segments = [dict(seg) for seg in _dedupe_by_key(raw_segments, "segment_id")]
    memories = _dedupe_by_key(raw_memories, "memory_id")
    observations = _dedupe_by_key(raw_observations, "observation_id")

    # Assign sequential turn_index per conversation where absent
    segs_by_conv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in segments:
        cid = seg.get("conversation_id")
        if cid:
            segs_by_conv[str(cid)].append(seg)

    for cid, conv_segs in tqdm(
        segs_by_conv.items(),
        total=len(segs_by_conv),
        desc="Preparing conversations",
        unit="conv",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        existing_indices = [
            int(seg["turn_index"])
            for seg in conv_segs
            if seg.get("turn_index") is not None
        ]
        next_idx = (max(existing_indices) + 1) if existing_indices else 0
        for seg in conv_segs:
            if seg.get("turn_index") is None:
                seg["turn_index"] = next_idx
                next_idx += 1

    known_conv_ids = {str(c["conversation_id"]) for c in conversations}
    for cid, conv_segs in segs_by_conv.items():
        if cid not in known_conv_ids:
            conversations.append(_synthesize_conversation(cid, conv_segs))
            known_conv_ids.add(cid)

    return conversations, segments, memories, observations


def load_into_manager(
    curated_dir: Path,
    manager: MemoryManager,
    *,
    recreate_collection: bool = False,
    show_progress: bool = True,
) -> dict[str, int]:
    """Load curated JSONL files from `curated_dir` into `manager` and return counts."""
    conversations, segments, memories, observations = load_curated_dataset(
        curated_dir, show_progress=show_progress
    )
    manager.qdrant.ensure_collection(recreate=recreate_collection)
    return manager.ingest_dataset(
        conversations=conversations,
        segments=segments,
        memories=memories,
        observations=observations,
        show_progress=show_progress,
    )


def build_arg_parser(defaults: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load curated JSONL datasets into MongoDB and Qdrant."
    )
    registry = get_persona_registry(defaults)
    parser.add_argument(
        "--persona",
        default=defaults.default_persona_id,
        choices=[persona.persona_id for persona in registry],
        help="Sets --curated-dir, --mongodb-db, and --collection; those flags still override it.",
    )
    parser.add_argument("--curated-dir", type=Path)
    parser.add_argument("--mongodb-uri", type=str, default=defaults.mongodb_uri)
    parser.add_argument("--mongodb-db", type=str)
    parser.add_argument("--qdrant-url", type=str, default=defaults.qdrant_url)
    parser.add_argument("--collection", type=str)
    parser.add_argument(
        "--embedding-backend",
        type=str,
        default=defaults.embedding_backend,
        choices=["auto", "bge_m3", "local_fallback"],
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Drop and recreate the Qdrant collection before indexing.",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use InMemoryMongoStore and Qdrant :memory: instead of live services.",
    )
    return parser


def main(argv: list[str] | None = None) -> dict[str, int]:
    defaults = get_settings()
    parser = build_arg_parser(defaults)
    args = parser.parse_args(argv)

    registry = get_persona_registry(defaults)
    scoped = settings_for_persona(defaults, registry.get(args.persona))
    curated_dir = args.curated_dir or scoped.curated_dir
    database = args.mongodb_db or scoped.mongodb_db_name
    collection = args.collection or scoped.qdrant_collection
    for other in registry:
        if other.persona_id != args.persona and (
            curated_dir.resolve() == other.curated_dir.resolve()
            or database == other.mongodb_db_name
            or collection == other.qdrant_collection
        ):
            parser.error(
                f"these flags use data of '{other.persona_id}'; pass --persona {other.persona_id} instead."
            )
    runtime_settings = scoped.model_copy(
        update={
            "curated_dir": curated_dir,
            "mongodb_uri": args.mongodb_uri,
            "mongodb_db_name": database,
            "qdrant_url": args.qdrant_url,
            "qdrant_collection": collection,
            "embedding_backend": args.embedding_backend,
        }
    )

    manager = MemoryManager.from_settings(
        runtime_settings,
        use_in_memory=bool(args.in_memory),
    )
    try:
        counts = load_into_manager(
            curated_dir,
            manager,
            recreate_collection=bool(args.recreate_collection),
        )
    finally:
        manager.close()

    # Print JSON counts ONLY — never log or print personal text.
    print(json.dumps(counts, indent=2))
    return counts


if __name__ == "__main__":
    main()
