"""MongoDB 7 source-of-truth adapter and thread-safe in-memory store for tests."""

from __future__ import annotations

import copy
from enum import Enum
import threading
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel
from pymongo import ASCENDING, MongoClient, ReplaceOne
from tqdm import tqdm

from app.schemas.memory import MemoryType, normalize_memory_type


def _serialize_record(record: BaseModel | Mapping[str, Any], key_field: str) -> dict[str, Any]:
    """Convert a Pydantic model or mapping into a Mongo-safe dict."""
    if isinstance(record, BaseModel):
        doc = record.model_dump(mode="json")
    else:
        doc = copy.deepcopy(dict(record))
        for k, v in list(doc.items()):
            if isinstance(v, Enum):
                doc[k] = v.value

    doc.pop("_id", None)

    if doc.get("memory_type") is not None:
        doc["memory_type"] = normalize_memory_type(doc["memory_type"]).value

    key_val = doc.get(key_field)
    if not key_val or not isinstance(key_val, str):
        raise ValueError(f"Record missing required string key '{key_field}'")
    return doc


def _serialize_chat_record(record: BaseModel | Mapping[str, Any]) -> dict[str, Any]:
    """Serialize a chat_history turn and strictly enforce AI-generated provenance."""
    doc = _serialize_record(record, "chat_id")
    raw_type = doc.get("memory_type", MemoryType.GENERATED.value)
    if normalize_memory_type(raw_type) != MemoryType.GENERATED:
        raise ValueError(
            "chat_history records must always have memory_type='generated'"
        )
    if doc.get("ai_generated") is False:
        raise ValueError("chat_history records must always have ai_generated=True")
    doc["memory_type"] = MemoryType.GENERATED.value
    doc["ai_generated"] = True
    doc["ai_generated_label"] = "AI-generated"
    return doc


@runtime_checkable
class MongoStore(Protocol):
    """Protocol implemented by both PyMongoStore and InMemoryMongoStore."""

    def ensure_indexes(self) -> None: ...

    def upsert_conversations(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int: ...

    def upsert_segments(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int: ...

    def upsert_memories(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int: ...

    def upsert_personality_observations(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int: ...

    def list_conversations(
        self,
        limit: int = 20,
        offset: int = 0,
        source_type: str | None = None,
        language: str | None = None,
        speaker: str | None = None,
        verified: bool | None = None,
    ) -> tuple[list[dict[str, Any]], int]: ...

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None: ...

    def get_segments_by_conversation(
        self, conversation_id: str, verified_only: bool = False
    ) -> list[dict[str, Any]]: ...

    def get_segments_by_ids(
        self, segment_ids: Sequence[str], verified_only: bool = False
    ) -> list[dict[str, Any]]: ...

    def iter_segment_texts(self) -> Iterable[str]: ...

    def list_memories(
        self,
        memory_type: str | MemoryType | None = None,
        category: str | None = None,
        exclude_generated: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]: ...

    def list_personality_observations(
        self, limit: int = 50
    ) -> list[dict[str, Any]]: ...

    def save_chat_record(
        self, record: BaseModel | Mapping[str, Any]
    ) -> dict[str, Any]: ...

    def get_chat_record(self, chat_id: str) -> dict[str, Any] | None: ...

    def get_chat_history(
        self, session_id: str, limit: int = 12
    ) -> list[dict[str, Any]]: ...

    def count_chat_history(self) -> int: ...

    def count_documents(self) -> dict[str, int]: ...

    def close(self) -> None: ...


class PyMongoStore:
    """Live MongoDB 7 adapter backed by pymongo."""

    def __init__(
        self,
        uri: str,
        db_name: str,
        client: MongoClient | None = None,
        server_selection_timeout_ms: int = 2000,
    ) -> None:
        self._owns_client = client is None
        self.client: MongoClient = (
            client
            if client is not None
            else MongoClient(uri, serverSelectionTimeoutMS=server_selection_timeout_ms)
        )
        self.db = self.client[db_name]
        self.conversations = self.db["conversations"]
        self.segments = self.db["segments"]
        self.memories = self.db["memories"]
        self.personality_observations = self.db["personality_observations"]
        self.chat_history = self.db["chat_history"]

    def ensure_indexes(self) -> None:
        self.conversations.create_index([("conversation_id", ASCENDING)], unique=True)
        self.conversations.create_index([("source_type", ASCENDING)])
        self.conversations.create_index([("language", ASCENDING)])
        self.conversations.create_index([("verified", ASCENDING)])
        self.conversations.create_index([("speakers", ASCENDING)])

        self.segments.create_index([("segment_id", ASCENDING)], unique=True)
        self.segments.create_index(
            [("conversation_id", ASCENDING), ("turn_index", ASCENDING)]
        )
        self.segments.create_index([("speaker", ASCENDING)])
        self.segments.create_index([("verified", ASCENDING)])
        self.segments.create_index([("language", ASCENDING)])

        self.memories.create_index([("memory_id", ASCENDING)], unique=True)
        self.memories.create_index([("memory_type", ASCENDING)])
        self.memories.create_index([("category", ASCENDING)])
        self.memories.create_index([("source_conversation", ASCENDING)])

        self.personality_observations.create_index(
            [("observation_id", ASCENDING)], unique=True
        )
        self.personality_observations.create_index([("category", ASCENDING)])

        self.chat_history.create_index([("chat_id", ASCENDING)], unique=True)
        self.chat_history.create_index(
            [("session_id", ASCENDING), ("created_at", ASCENDING)]
        )
        self.chat_history.create_index([("memory_type", ASCENDING)])

    def _bulk_upsert(
        self,
        collection: Any,
        records: Sequence[BaseModel | Mapping[str, Any]],
        key_field: str,
        *,
        batch_size: int = 1000,
        show_progress: bool = False,
    ) -> int:
        if not records:
            return 0
        docs = [_serialize_record(rec, key_field) for rec in records]
        ops = [
            ReplaceOne({key_field: doc[key_field]}, doc, upsert=True) for doc in docs
        ]
        step = max(1, batch_size)
        col_name = getattr(collection, "name", key_field)
        with tqdm(
            total=len(ops),
            desc=f"MongoDB upsert ({col_name})",
            unit="doc",
            leave=False,
            dynamic_ncols=True,
            disable=not show_progress,
        ) as pbar:
            for i in range(0, len(ops), step):
                batch = ops[i : i + step]
                collection.bulk_write(batch, ordered=False)
                pbar.update(len(batch))
        return len(docs)

    def upsert_conversations(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._bulk_upsert(
            self.conversations,
            records,
            "conversation_id",
            show_progress=show_progress,
        )

    def upsert_segments(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._bulk_upsert(
            self.segments,
            records,
            "segment_id",
            show_progress=show_progress,
        )

    def upsert_memories(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._bulk_upsert(
            self.memories,
            records,
            "memory_id",
            show_progress=show_progress,
        )

    def upsert_personality_observations(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._bulk_upsert(
            self.personality_observations,
            records,
            "observation_id",
            show_progress=show_progress,
        )

    def list_conversations(
        self,
        limit: int = 20,
        offset: int = 0,
        source_type: str | None = None,
        language: str | None = None,
        speaker: str | None = None,
        verified: bool | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        query: dict[str, Any] = {}
        if source_type is not None:
            query["source_type"] = source_type
        if language is not None:
            query["language"] = language
        if speaker is not None:
            query["speakers"] = speaker
        if verified is not None:
            query["verified"] = verified

        total = int(self.conversations.count_documents(query))
        if limit <= 0:
            return [], total

        cursor = (
            self.conversations.find(query, {"_id": 0})
            .sort([("conversation_id", ASCENDING)])
            .skip(max(0, offset))
            .limit(limit)
        )
        return list(cursor), total

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        return self.conversations.find_one(
            {"conversation_id": conversation_id}, {"_id": 0}
        )

    def get_segments_by_conversation(
        self, conversation_id: str, verified_only: bool = False
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"conversation_id": conversation_id}
        if verified_only:
            query["verified"] = True
        cursor = self.segments.find(query, {"_id": 0}).sort(
            [("turn_index", ASCENDING), ("segment_id", ASCENDING)]
        )
        return list(cursor)

    def get_segments_by_ids(
        self, segment_ids: Sequence[str], verified_only: bool = False
    ) -> list[dict[str, Any]]:
        if not segment_ids:
            return []
        unique_ids = list(dict.fromkeys(segment_ids))
        query: dict[str, Any] = {"segment_id": {"$in": unique_ids}}
        if verified_only:
            query["verified"] = True
        by_id = {
            doc["segment_id"]: doc
            for doc in self.segments.find(query, {"_id": 0})
        }
        return [by_id[sid] for sid in segment_ids if sid in by_id]

    def iter_segment_texts(self) -> Iterable[str]:
        """Original text of every stored turn."""
        for doc in self.segments.find({}, {"_id": 0, "text_original": 1}):
            yield doc.get("text_original") or ""

    def list_memories(
        self,
        memory_type: str | MemoryType | None = None,
        category: str | None = None,
        exclude_generated: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        query: dict[str, Any] = {}
        if category is not None:
            query["category"] = category

        if memory_type is not None:
            normalized = normalize_memory_type(memory_type).value
            if exclude_generated and normalized == MemoryType.GENERATED.value:
                return []
            query["memory_type"] = normalized
        elif exclude_generated:
            query["memory_type"] = {"$ne": MemoryType.GENERATED.value}

        cursor = (
            self.memories.find(query, {"_id": 0})
            .sort([("memory_id", ASCENDING)])
            .skip(max(0, offset))
            .limit(limit)
        )
        return list(cursor)

    def list_personality_observations(
        self, limit: int = 50
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        cursor = (
            self.personality_observations.find({}, {"_id": 0})
            .sort([("observation_id", ASCENDING)])
            .limit(limit)
        )
        return list(cursor)

    def save_chat_record(
        self, record: BaseModel | Mapping[str, Any]
    ) -> dict[str, Any]:
        doc = _serialize_chat_record(record)
        self.chat_history.replace_one({"chat_id": doc["chat_id"]}, doc, upsert=True)
        return copy.deepcopy(doc)

    def get_chat_record(self, chat_id: str) -> dict[str, Any] | None:
        return self.chat_history.find_one({"chat_id": chat_id}, {"_id": 0})

    def get_chat_history(
        self, session_id: str, limit: int = 12
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        cursor = (
            self.chat_history.find({"session_id": session_id}, {"_id": 0})
            .sort([("created_at", -1), ("chat_id", -1)])
            .limit(limit)
        )
        docs = list(cursor)
        docs.reverse()
        return docs

    def count_chat_history(self) -> int:
        return int(self.chat_history.count_documents({}))

    def count_documents(self) -> dict[str, int]:
        return {
            "conversations": int(self.conversations.count_documents({})),
            "segments": int(self.segments.count_documents({})),
            "memories": int(self.memories.count_documents({})),
            "personality_observations": int(
                self.personality_observations.count_documents({})
            ),
        }

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


class InMemoryMongoStore:
    """Thread-safe in-memory MongoStore for unit tests and offline evaluation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conversations: dict[str, dict[str, Any]] = {}
        self._segments: dict[str, dict[str, Any]] = {}
        self._memories: dict[str, dict[str, Any]] = {}
        self._personality_observations: dict[str, dict[str, Any]] = {}
        self._chat_history: dict[str, dict[str, Any]] = {}

    def ensure_indexes(self) -> None:
        return None

    def _upsert_into(
        self,
        store: dict[str, dict[str, Any]],
        records: Sequence[BaseModel | Mapping[str, Any]],
        key_field: str,
        *,
        show_progress: bool = False,
    ) -> int:
        if not records:
            return 0
        docs = [_serialize_record(rec, key_field) for rec in records]
        with self._lock:
            for doc in tqdm(
                docs,
                desc=f"Store upsert ({key_field})",
                unit="doc",
                leave=False,
                dynamic_ncols=True,
                mininterval=0.2,
                disable=not show_progress,
            ):
                store[doc[key_field]] = copy.deepcopy(doc)
        return len(docs)

    def upsert_conversations(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._upsert_into(
            self._conversations,
            records,
            "conversation_id",
            show_progress=show_progress,
        )

    def upsert_segments(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._upsert_into(
            self._segments,
            records,
            "segment_id",
            show_progress=show_progress,
        )

    def upsert_memories(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._upsert_into(
            self._memories,
            records,
            "memory_id",
            show_progress=show_progress,
        )

    def upsert_personality_observations(
        self,
        records: Sequence[BaseModel | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        return self._upsert_into(
            self._personality_observations,
            records,
            "observation_id",
            show_progress=show_progress,
        )

    def list_conversations(
        self,
        limit: int = 20,
        offset: int = 0,
        source_type: str | None = None,
        language: str | None = None,
        speaker: str | None = None,
        verified: bool | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        with self._lock:
            matched: list[dict[str, Any]] = []
            for doc in self._conversations.values():
                if source_type is not None and doc.get("source_type") != source_type:
                    continue
                if language is not None and doc.get("language") != language:
                    continue
                if speaker is not None and speaker not in (doc.get("speakers") or []):
                    continue
                if verified is not None and doc.get("verified") is not verified:
                    continue
                matched.append(copy.deepcopy(doc))

        matched.sort(key=lambda d: d["conversation_id"])
        total = len(matched)
        if limit <= 0:
            return [], total
        start = max(0, offset)
        return matched[start : start + limit], total

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._lock:
            doc = self._conversations.get(conversation_id)
            return copy.deepcopy(doc) if doc is not None else None

    def get_segments_by_conversation(
        self, conversation_id: str, verified_only: bool = False
    ) -> list[dict[str, Any]]:
        with self._lock:
            matched = [
                copy.deepcopy(doc)
                for doc in self._segments.values()
                if doc.get("conversation_id") == conversation_id
                and (not verified_only or doc.get("verified") is True)
            ]
        matched.sort(
            key=lambda d: (
                d.get("turn_index") is not None,
                d.get("turn_index") if d.get("turn_index") is not None else -1,
                d.get("segment_id", ""),
            )
        )
        return matched

    def get_segments_by_ids(
        self, segment_ids: Sequence[str], verified_only: bool = False
    ) -> list[dict[str, Any]]:
        if not segment_ids:
            return []
        with self._lock:
            results: list[dict[str, Any]] = []
            for sid in segment_ids:
                doc = self._segments.get(sid)
                if doc is None:
                    continue
                if verified_only and doc.get("verified") is not True:
                    continue
                results.append(copy.deepcopy(doc))
            return results

    def iter_segment_texts(self) -> Iterable[str]:
        with self._lock:
            return [doc.get("text_original") or "" for doc in self._segments.values()]

    def list_memories(
        self,
        memory_type: str | MemoryType | None = None,
        category: str | None = None,
        exclude_generated: bool = True,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []

        target_type: str | None = None
        if memory_type is not None:
            target_type = normalize_memory_type(memory_type).value
            if exclude_generated and target_type == MemoryType.GENERATED.value:
                return []

        with self._lock:
            matched: list[dict[str, Any]] = []
            for doc in self._memories.values():
                if category is not None and doc.get("category") != category:
                    continue
                doc_type = doc.get("memory_type")
                if target_type is not None:
                    if doc_type != target_type:
                        continue
                elif exclude_generated and doc_type == MemoryType.GENERATED.value:
                    continue
                matched.append(copy.deepcopy(doc))

        matched.sort(key=lambda d: d["memory_id"])
        start = max(0, offset)
        return matched[start : start + limit]

    def list_personality_observations(
        self, limit: int = 50
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._lock:
            matched = [
                copy.deepcopy(doc) for doc in self._personality_observations.values()
            ]
        matched.sort(key=lambda d: d["observation_id"])
        return matched[:limit]

    def save_chat_record(
        self, record: BaseModel | Mapping[str, Any]
    ) -> dict[str, Any]:
        doc = _serialize_chat_record(record)
        with self._lock:
            self._chat_history[doc["chat_id"]] = copy.deepcopy(doc)
        return copy.deepcopy(doc)

    def get_chat_record(self, chat_id: str) -> dict[str, Any] | None:
        with self._lock:
            doc = self._chat_history.get(chat_id)
            return copy.deepcopy(doc) if doc is not None else None

    def get_chat_history(
        self, session_id: str, limit: int = 12
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        with self._lock:
            matched = [
                copy.deepcopy(doc)
                for doc in self._chat_history.values()
                if doc.get("session_id") == session_id
            ]
        matched.sort(key=lambda d: (str(d.get("created_at") or ""), d["chat_id"]))
        return matched[-limit:]

    def count_chat_history(self) -> int:
        with self._lock:
            return len(self._chat_history)

    def count_documents(self) -> dict[str, int]:
        with self._lock:
            return {
                "conversations": len(self._conversations),
                "segments": len(self._segments),
                "memories": len(self._memories),
                "personality_observations": len(self._personality_observations),
            }

    def close(self) -> None:
        return None


def create_mongo_store(
    uri: str,
    db_name: str,
    server_selection_timeout_ms: int = 2000,
) -> MongoStore:
    """Create either InMemoryMongoStore ('memory://') or live PyMongoStore."""
    if uri == "memory://":
        return InMemoryMongoStore()
    return PyMongoStore(
        uri=uri,
        db_name=db_name,
        server_selection_timeout_ms=server_selection_timeout_ms,
    )
