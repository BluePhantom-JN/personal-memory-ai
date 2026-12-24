"""Regression tests for concurrent access on InMemoryMongoStore and MemoryManager."""

from __future__ import annotations

import concurrent.futures

from app.core.config import Settings
from app.database.mongodb import create_mongo_store
from app.memory.memory_manager import MemoryManager
from app.schemas.memory import ConversationRecord, MemoryType, SegmentRecord


def test_inmemory_mongo_store_concurrent_reads_and_writes():
    mongo = create_mongo_store("memory://", "concurrent_mongo_test")

    def writer(worker_id: int) -> None:
        for i in range(40):
            cid = f"c_{worker_id}_{i % 5}"
            mongo.upsert_conversations(
                [
                    {
                        "conversation_id": cid,
                        "source_type": "whatsapp",
                        "language": "en",
                        "speakers": ["mother", "son"],
                        "message_count": 3,
                        "verified": True,
                    }
                ]
            )
            mongo.upsert_segments(
                [
                    {
                        "segment_id": f"{cid}_s_{i}",
                        "conversation_id": cid,
                        "turn_index": i,
                        "speaker": "mother",
                        "text_original": f"turn {i}",
                        "language": "en",
                        "verified": True,
                    }
                ]
            )
            mongo.upsert_memories(
                [
                    {
                        "memory_id": f"m_{worker_id}_{i}",
                        "category": "routine",
                        "description": f"memory {i}",
                        "memory_type": "verified",
                    }
                ]
            )

    def reader(worker_id: int) -> None:
        for i in range(40):
            mongo.list_conversations(limit=10, offset=0)
            mongo.get_conversation(f"c_{worker_id % 4}_{i % 5}")
            mongo.get_segments_by_conversation(f"c_{worker_id % 4}_{i % 5}")
            mongo.get_segments_by_ids([f"c_{worker_id % 4}_0_s_{i}"])
            mongo.list_memories(limit=20)
            mongo.count_documents()

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(writer, w) for w in range(4)] + [
            pool.submit(reader, w) for w in range(4)
        ]
        for fut in futs:
            fut.result()


def test_memory_manager_in_memory_concurrent_ingest_and_search():
    """Concurrent writes and searches against in-memory MemoryManager must not race."""
    manager = MemoryManager.from_settings(
        Settings(embedding_backend="local_fallback"),
        use_in_memory=True,
    )
    try:
        seed_conv = ConversationRecord(
            conversation_id="seed_conv",
            source_type="whatsapp",
            language="en",
            speakers=["mother", "son"],
            message_count=3,
            verified=True,
            memory_type=MemoryType.VERIFIED,
        )
        seed_segs = [
            SegmentRecord(
                segment_id=f"seed_s_{i}",
                conversation_id="seed_conv",
                turn_index=i,
                source_type="whatsapp",
                speaker="mother" if i % 2 == 0 else "son",
                date="12/05/24",
                time="9:30 am",
                text_original=f"Vellore clinic checkup turn {i}",
                language="en",
                verified=True,
                memory_type=MemoryType.VERIFIED,
            )
            for i in range(3)
        ]
        manager.ingest_dataset([seed_conv], seed_segs)

        def writer(worker_id: int) -> None:
            for i in range(10):
                cid = f"conc_{worker_id}_{i}"
                conv = ConversationRecord(
                    conversation_id=cid,
                    source_type="whatsapp",
                    language="en",
                    speakers=["mother", "son"],
                    message_count=3,
                    verified=True,
                    memory_type=MemoryType.VERIFIED,
                )
                segs = [
                    SegmentRecord(
                        segment_id=f"{cid}_s_{j}",
                        conversation_id=cid,
                        turn_index=j,
                        source_type="whatsapp",
                        speaker="mother" if j % 2 == 0 else "son",
                        date="12/05/24",
                        time="9:30 am",
                        text_original=f"Vellore clinic follow-up {worker_id} {i} {j}",
                        language="en",
                        verified=True,
                        memory_type=MemoryType.VERIFIED,
                    )
                    for j in range(3)
                ]
                manager.ingest_dataset([conv], segs)

        def reader(_worker_id: int) -> None:
            for _ in range(15):
                resp = manager.search_memories("Vellore clinic", top_k=5, mode="hybrid")
                assert resp.total >= 1
                manager.list_conversations(limit=10)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(writer, w) for w in range(3)] + [
                pool.submit(reader, w) for w in range(3)
            ]
            for fut in futs:
                fut.result()
    finally:
        manager.close()
