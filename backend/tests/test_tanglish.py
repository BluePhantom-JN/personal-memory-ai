"""Tanglish query conversion and the search relevance check."""

from __future__ import annotations

import pytest

from app.memory.embeddings import LocalMultilingualEmbedder
from app.memory.memory_manager import MemoryManager
from app.memory.tanglish import TanglishConverter, is_tanglish
from app.database.mongodb import create_mongo_store
from app.database.qdrant import QdrantVectorStore

TURNS = [
    "மழை பெய்யுது, சுவரில் ஈரம்",
    "வேலைக்கு போகணும், பழைய புத்தகம் படி படி படி",
    "அது பத்தி அப்புறம் சொல்றேன்",
    "சம்பளம் வந்துச்சா?",
]


@pytest.mark.parametrize(
    ("typed", "tamil"),
    [
        ("mazhai", "மழை"),
        ("malai", "மழை"),
        ("velaikku", "வேலைக்கு"),
        ("pathi", "பத்தி"),  # not படி, though that word is more frequent
        ("sambalamum", "சம்பளம்"),
        ("xylophone", None),
    ],
)
def test_words_match_by_sound(typed, tamil):
    assert TanglishConverter(TURNS).convert_word(typed) == tamil


def test_only_tanglish_is_converted():
    converter = TanglishConverter(TURNS)
    assert converter.convert("pazhaya mazhai, xylophone?") == "பழைய மழை, xylophone?"
    assert converter.convert("What did you say about the rain?") is None
    assert converter.convert("மழை பத்தி") is None
    assert not is_tanglish("123 ?")


def _manager(turns=TURNS, **kwargs) -> MemoryManager:
    manager = MemoryManager(
        mongo=create_mongo_store("memory://", "tanglish_test"),
        qdrant=QdrantVectorStore(url=":memory:", collection_name="tanglish_test", dense_dim=256),
        embedder=LocalMultilingualEmbedder(dense_dim=256),
        min_dense_score=0.0,
        min_sparse_score=0.0,
        **kwargs,
    )
    segments = [
        {
            "segment_id": f"s{i}", "conversation_id": "c1", "turn_index": i, "speaker": "mother",
            "text_original": text, "language": "ta", "verified": True, "source_file": "c1.wav",
            "source_type": "audio",
        }
        for i, text in enumerate(turns)
    ]
    conversation = {"conversation_id": "c1", "source_file": "c1.wav", "source_type": "audio"}
    manager.ingest_dataset([conversation], segments, show_progress=False)
    return manager


def test_search_uses_the_converted_query():
    on = _manager(convert_tanglish=True).search_memories("mazhai pathi")
    assert (on.normalized_query, on.converted_query) == ("mazhai pathi", "மழை பத்தி")
    assert on.results
    assert _manager().search_memories("mazhai pathi").converted_query is None


def test_typed_tanglish_messages_stay_searchable():
    typed = "naalaiku mazhai varuma paaru"
    manager = _manager([*TURNS, "சரி", "ஆமா", "இல்ல", typed], convert_tanglish=True)
    seen = []
    encode = manager.embedder.encode_documents
    manager.embedder.encode_documents = lambda texts: seen.extend(texts) or encode(texts)
    response = manager.search_memories("mazhai varuma")
    assert seen == [response.converted_query, "mazhai varuma"]
    assert any(typed in result.text for result in response.results)

    # Without typed messages, only the converted text is searched
    assert not TanglishConverter(TURNS).has_latin_turns


@pytest.mark.parametrize("mode", ["hybrid", "dense", "keyword"])
def test_weak_results_are_returned_but_marked_not_relevant(mode):
    query = "மழை"
    assert _manager().search_memories(query, mode=mode).relevant
    strict = _manager(relevant_dense_score=1e6, relevant_sparse_score=1e6)
    weak = strict.search_memories(query, mode=mode)
    assert weak.results and not weak.relevant
