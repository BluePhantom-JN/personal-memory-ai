"""Multilingual dense + sparse embeddings (BGE-M3 lazy wrapper + CPU fallback)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
import hashlib
import importlib.util
import math
import re
import threading
from typing import Any, Sequence

from pydantic import BaseModel, Field
from tqdm import tqdm

from app.schemas.memory import SparseEmbedding

_TOKEN_RE = re.compile(r"[\u0B80-\u0BFF]+|[a-z0-9]+", re.IGNORECASE)
_MAX_SPARSE_INDEX = 0x7FFFFFFE  # Ensures positive 31-bit integer index >= 1

# Strictly generic, non-personal Tamil <-> English everyday conversational concepts
# used only to align cross-lingual semantic representations in the CPU fallback embedder.
_CONCEPT_ANCHORS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "concept:food": (
        (
            "food",
            "meal",
            "meals",
            "eat",
            "ate",
            "eating",
            "breakfast",
            "lunch",
            "dinner",
            "hungry",
            "cook",
            "cooked",
            "cooking",
            "kitchen",
            "rice",
            "tiffin",
            "coffee",
            "tea",
            "water",
            "snack",
            "snacks",
            "fruit",
            "fruits",
            "milk",
            "dish",
            "recipe",
        ),
        (
            "சாப்ப",
            "உணவு",
            "சமையல்",
            "சமை",
            "பசி",
            "காலை",
            "மதியம்",
            "இரவு",
            "சாதம்",
            "டிபன்",
            "காபி",
            "தேநீர்",
            "தண்ணீர்",
            "பழம்",
            "பால்",
            "ருசி",
        ),
    ),
    "concept:health": (
        (
            "health",
            "doctor",
            "hospital",
            "clinic",
            "medicine",
            "medicines",
            "tablet",
            "tablets",
            "pill",
            "fever",
            "cold",
            "cough",
            "headache",
            "pain",
            "sick",
            "ill",
            "checkup",
            "pharmacy",
            "prescription",
            "healthy",
            "recovery",
        ),
        (
            "உடல்",
            "உடம்பு",
            "மருத்து",
            "மருந்த",
            "ஆஸ்பத்திரி",
            "காய்ச்ச",
            "சளி",
            "இருமல்",
            "தலைவலி",
            "வலி",
            "நோய்",
            "மாத்திரை",
            "சிகிச்சை",
            "நலம்",
            "சுகம்",
        ),
    ),
    "concept:career": (
        (
            "career",
            "job",
            "work",
            "working",
            "office",
            "interview",
            "interviews",
            "company",
            "salary",
            "meeting",
            "project",
            "manager",
            "team",
            "resume",
            "offer",
            "promotion",
            "deadline",
        ),
        (
            "வேலை",
            "அலுவலக",
            "நேர்முக",
            "இன்டர்வியூ",
            "சம்பள",
            "நிறுவன",
            "தொழில்",
            "பணி",
            "புராஜெக்ட்",
            "மீட்டிங்",
        ),
    ),
    "concept:study": (
        (
            "study",
            "studying",
            "studied",
            "exam",
            "exams",
            "test",
            "college",
            "school",
            "university",
            "class",
            "classes",
            "book",
            "books",
            "homework",
            "assignment",
            "marks",
            "grade",
            "result",
            "results",
            "prepare",
            "preparing",
            "preparation",
            "learn",
        ),
        (
            "படிப்",
            "படிக்க",
            "படித்",
            "தேர்வு",
            "பரீட்சை",
            "கல்லூரி",
            "பள்ளி",
            "புத்தக",
            "பாடம்",
            "மதிப்பெண்",
            "தயார்",
        ),
    ),
    "concept:travel": (
        (
            "travel",
            "trip",
            "journey",
            "train",
            "bus",
            "flight",
            "ticket",
            "tickets",
            "station",
            "airport",
            "reach",
            "reached",
            "arrived",
            "leave",
            "leaving",
            "drive",
            "driving",
            "commute",
            "luggage",
            "bag",
        ),
        (
            "பயண",
            "ரயில்",
            "பேருந்து",
            "பஸ்",
            "விமான",
            "டிக்கெட்",
            "நிலையம்",
            "போய்",
            "சேர்ந்த",
            "வந்த",
            "கிளம்ப",
            "வண்டி",
        ),
    ),
    "concept:family": (
        (
            "family",
            "mother",
            "mom",
            "amma",
            "son",
            "father",
            "dad",
            "parent",
            "parents",
            "home",
            "house",
            "relatives",
            "brother",
            "sister",
            "grandmother",
            "grandfather",
            "visit",
        ),
        (
            "குடும்ப",
            "அம்மா",
            "மகன்",
            "அப்பா",
            "வீடு",
            "வீட்",
            "உறவினர்",
            "அண்ணன்",
            "தம்பி",
            "அக்கா",
            "தங்கை",
            "பாட்டி",
            "தாத்தா",
        ),
    ),
    "concept:sleep": (
        (
            "sleep",
            "slept",
            "sleeping",
            "rest",
            "tired",
            "wake",
            "woke",
            "morning",
            "night",
            "bed",
            "nap",
            "late",
            "early",
        ),
        (
            "தூங்க",
            "தூக்க",
            "உறங்க",
            "ஓய்வு",
            "களைப்",
            "எழுந்த",
            "விடிய",
            "படு",
        ),
    ),
    "concept:care": (
        (
            "advice",
            "care",
            "careful",
            "safe",
            "safely",
            "worry",
            "worried",
            "calm",
            "relax",
            "happy",
            "happiness",
            "proud",
            "bless",
            "blessing",
            "support",
            "help",
            "promise",
            "remember",
        ),
        (
            "கவன",
            "பத்திர",
            "கவலை",
            "அமைதி",
            "சந்தோஷ",
            "மகிழ்ச்சி",
            "பெருமை",
            "ஆசீர்வாத",
            "உதவி",
            "நம்பிக்கை",
            "நல்ல",
            "யோசனை",
        ),
    ),
    "concept:communication": (
        (
            "call",
            "called",
            "calling",
            "phone",
            "message",
            "messages",
            "text",
            "talk",
            "talked",
            "talking",
            "speak",
            "voice",
            "video",
            "reply",
        ),
        (
            "போன்",
            "அழைப்",
            "கூப்பிடு",
            "பேசு",
            "பேச",
            "செய்தி",
            "மெசேஜ்",
            "பதில்",
        ),
    ),
    "concept:weather": (
        (
            "weather",
            "rain",
            "raining",
            "rainy",
            "umbrella",
            "sun",
            "sunny",
            "hot",
            "heat",
            "cool",
            "climate",
            "wind",
            "storm",
        ),
        (
            "மழை",
            "வெயில்",
            "குளிர்",
            "வானிலை",
            "குடை",
            "காற்று",
            "புயல்",
            "சூடு",
        ),
    ),
    "concept:shopping": (
        (
            "shop",
            "shopping",
            "market",
            "grocery",
            "groceries",
            "vegetables",
            "buy",
            "bought",
            "price",
            "money",
            "bank",
            "rent",
            "bill",
            "bills",
            "expense",
        ),
        (
            "கடை",
            "சந்தை",
            "காய்கறி",
            "வாங்க",
            "விலை",
            "பணம்",
            "வங்கி",
            "வாடகை",
            "செலவு",
        ),
    ),
    "concept:festival": (
        (
            "festival",
            "temple",
            "prayer",
            "pray",
            "pooja",
            "celebration",
            "celebrate",
            "holiday",
            "lamp",
            "sweets",
            "new",
        ),
        (
            "பண்டிகை",
            "திருவிழா",
            "கோவில்",
            "கோயில்",
            "பூஜை",
            "பிரார்த்தனை",
            "விடுமுறை",
            "விளக்கு",
            "இனிப்பு",
        ),
    ),
}

_EXACT_ENGLISH_TO_CONCEPTS: dict[str, tuple[str, ...]] = {}
_TAMIL_PREFIXES_BY_CONCEPT: list[tuple[str, str]] = []
for _concept_id, (_en_words, _ta_prefixes) in _CONCEPT_ANCHORS.items():
    for _w in _en_words:
        _EXACT_ENGLISH_TO_CONCEPTS.setdefault(_w, ())
        _EXACT_ENGLISH_TO_CONCEPTS[_w] = _EXACT_ENGLISH_TO_CONCEPTS[_w] + (_concept_id,)
    for _prefix in _ta_prefixes:
        _TAMIL_PREFIXES_BY_CONCEPT.append((_prefix, _concept_id))


class EmbeddingOutput(BaseModel):
    """Combined dense and sparse representation for a document or query."""

    dense: list[float]
    sparse: SparseEmbedding = Field(default_factory=SparseEmbedding)


def _stable_hash_bytes(value: str, salt: str = "") -> bytes:
    payload = f"{salt}:{value}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=8).digest()


def _stable_positive_index(token: str) -> int:
    digest = _stable_hash_bytes(token, salt="sparse")
    raw = int.from_bytes(digest[:4], byteorder="big", signed=False)
    return 1 + (raw % _MAX_SPARSE_INDEX)


def _l2_normalize_dense(vec: list[float]) -> list[float]:
    norm_sq = sum(x * x for x in vec)
    if norm_sq <= 0.0:
        return vec
    norm = math.sqrt(norm_sq)
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def _build_sparse_embedding(raw_weights: dict[int, float]) -> SparseEmbedding:
    if not raw_weights:
        return SparseEmbedding()
    filtered = {idx: float(w) for idx, w in raw_weights.items() if idx >= 0 and math.isfinite(w) and w > 0.0}
    if not filtered:
        return SparseEmbedding()
    norm_sq = sum(w * w for w in filtered.values())
    if norm_sq <= 0.0:
        return SparseEmbedding()
    norm = math.sqrt(norm_sq)
    if norm == 0.0:
        return SparseEmbedding()

    sorted_items = sorted(filtered.items(), key=lambda pair: pair[0])
    indices = [idx for idx, _ in sorted_items]
    values = [w / norm for _, w in sorted_items]
    return SparseEmbedding(indices=indices, values=values)


def _tokenize(text: str) -> list[str]:
    if not text:
        return []
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _extract_concept_anchors(tokens: Sequence[str]) -> Counter[str]:
    concepts: Counter[str] = Counter()
    for tok in tokens:
        if "a" <= tok[0] <= "z" or tok[0].isdigit():
            for concept_id in _EXACT_ENGLISH_TO_CONCEPTS.get(tok, ()):
                concepts[concept_id] += 1
        elif "\u0B80" <= tok[0] <= "\u0BFF":
            for prefix, concept_id in _TAMIL_PREFIXES_BY_CONCEPT:
                if tok.startswith(prefix) or prefix in tok:
                    concepts[concept_id] += 1
    return concepts


class BaseEmbedder(ABC):
    """Abstract embedder interface for dense + sparse hybrid indexing & search."""

    dense_dim: int

    @abstractmethod
    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        show_progress: bool = False,
    ) -> list[EmbeddingOutput]:
        """Encode a batch of document texts into dense and sparse embeddings."""

    @abstractmethod
    def encode_query(self, text: str) -> EmbeddingOutput:
        """Encode a single search query into dense and sparse embeddings."""


# FlagEmbedding runs the first batch of every encode() call twice, to test that it fits in memory.
# Passing many batches per call keeps that cost small; the model still runs `batch_size` at a time.
_BATCHES_PER_ENCODE_CALL = 16


class BGEM3Embedder(BaseEmbedder):
    """Lazy-loaded FlagEmbedding BAAI/bge-m3 embedder."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        dense_dim: int = 1024,
        use_fp16: bool = False,
        batch_size: int = 16,
    ) -> None:
        if dense_dim <= 0:
            raise ValueError(f"dense_dim must be positive, got {dense_dim}")
        self.model_name = model_name
        self.dense_dim = dense_dim
        self.use_fp16 = use_fp16
        self.batch_size = batch_size
        self._model: Any = None
        self._load_lock = threading.Lock()  # one embedder serves every persona

    def _load_model(self) -> Any:
        with self._load_lock:
            if self._model is None:
                from FlagEmbedding import BGEM3FlagModel  # type: ignore[import-not-found]

                self._model = BGEM3FlagModel(self.model_name, use_fp16=self.use_fp16)
        return self._model

    @staticmethod
    def _lexical_dict_to_sparse(lexical_weights: dict[Any, Any] | None) -> SparseEmbedding:
        if not lexical_weights:
            return SparseEmbedding()
        aggregated: dict[int, float] = {}
        for key, raw_val in lexical_weights.items():
            try:
                weight = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(weight) or weight <= 0.0:
                continue

            if isinstance(key, int) and key >= 0:
                idx = key
            elif isinstance(key, str) and key.isdigit():
                idx = int(key)
            else:
                idx = _stable_positive_index(str(key))
            aggregated[idx] = aggregated.get(idx, 0.0) + weight

        return _build_sparse_embedding(aggregated)

    def _encode_batch(
        self,
        texts: Sequence[str],
        *,
        show_progress: bool = False,
    ) -> list[EmbeddingOutput]:
        if not texts:
            return []
        model = self._load_model()
        step = max(1, self.batch_size) * _BATCHES_PER_ENCODE_CALL
        outputs: list[EmbeddingOutput] = []

        with tqdm(
            total=len(texts),
            desc="Embedding documents (BGE-M3)",
            unit="doc",
            leave=False,
            dynamic_ncols=True,
            disable=not show_progress,
        ) as pbar:
            for i in range(0, len(texts), step):
                batch = list(texts[i : i + step])
                encoded = model.encode(
                    batch,
                    batch_size=self.batch_size,
                    return_dense=True,
                    return_sparse=True,
                    return_colbert_vecs=False,
                )
                dense_vecs = encoded["dense_vecs"]
                lexical_list = encoded["lexical_weights"]

                for raw_dense, raw_sparse in zip(dense_vecs, lexical_list):
                    dense_list = [float(x) for x in raw_dense][: self.dense_dim]
                    if len(dense_list) < self.dense_dim:
                        dense_list.extend([0.0] * (self.dense_dim - len(dense_list)))
                    dense_normed = _l2_normalize_dense(dense_list)
                    sparse = self._lexical_dict_to_sparse(raw_sparse)
                    outputs.append(EmbeddingOutput(dense=dense_normed, sparse=sparse))
                pbar.update(len(batch))
        return outputs

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        show_progress: bool = False,
    ) -> list[EmbeddingOutput]:
        return self._encode_batch(texts, show_progress=show_progress)

    def encode_query(self, text: str) -> EmbeddingOutput:
        if not text or not text.strip():
            return EmbeddingOutput(
                dense=[0.0] * self.dense_dim,
                sparse=SparseEmbedding(),
            )
        return self._encode_batch([text])[0]


class LocalMultilingualEmbedder(BaseEmbedder):
    """Deterministic zero-ML-dependency CPU embedder for Tamil, English, and mixed text."""

    def __init__(self, dense_dim: int = 1024) -> None:
        if dense_dim <= 0:
            raise ValueError(f"dense_dim must be positive, got {dense_dim}")
        self.dense_dim = dense_dim

    def _project_feature(self, vec: list[float], feature: str, weight: float) -> None:
        digest = _stable_hash_bytes(feature, salt="dense")
        b1 = int.from_bytes(digest[:4], byteorder="big", signed=False) % self.dense_dim
        s1 = 1.0 if (digest[4] & 1) == 0 else -1.0
        b2 = int.from_bytes(digest[4:8], byteorder="big", signed=False) % self.dense_dim
        s2 = 1.0 if (digest[0] & 1) == 0 else -1.0
        vec[b1] += s1 * weight
        vec[b2] += s2 * (0.5 * weight)

    def _encode_single(self, text: str) -> EmbeddingOutput:
        tokens = _tokenize(text)
        if not tokens:
            return EmbeddingOutput(
                dense=[0.0] * self.dense_dim,
                sparse=SparseEmbedding(),
            )

        token_counts = Counter(tokens)

        # Sparse lexical vector: exact Tamil & Latin tokens with sublinear TF
        raw_sparse: dict[int, float] = {}
        for tok, count in token_counts.items():
            idx = _stable_positive_index(tok)
            tf_weight = 1.0 + math.log(count)
            raw_sparse[idx] = raw_sparse.get(idx, 0.0) + tf_weight
        sparse = _build_sparse_embedding(raw_sparse)

        # Dense 1024-dim vector: word tokens + char 3-5-grams + bilingual concept anchors
        dense = [0.0] * self.dense_dim

        for tok, count in token_counts.items():
            w = 1.5 * (1.0 + math.log(count))
            self._project_feature(dense, f"w:{tok}", w)

            # Character 3-5-grams handle Tamil agglutinative morphology and subword overlap
            padded = f"^{tok}$"
            n_chars = len(padded)
            for n in (3, 4, 5):
                if n_chars < n:
                    continue
                ngram_weight = 0.45 / math.sqrt(max(1, n_chars - n + 1))
                for i in range(n_chars - n + 1):
                    gram = padded[i : i + n]
                    self._project_feature(dense, f"g{n}:{gram}", ngram_weight)

        concept_counts = _extract_concept_anchors(tokens)
        for concept_id, count in concept_counts.items():
            w = 2.0 * (1.0 + math.log(count))
            self._project_feature(dense, concept_id, w)

        return EmbeddingOutput(
            dense=_l2_normalize_dense(dense),
            sparse=sparse,
        )

    def encode_documents(
        self,
        texts: Sequence[str],
        *,
        show_progress: bool = False,
    ) -> list[EmbeddingOutput]:
        return [
            self._encode_single(text)
            for text in tqdm(
                texts,
                desc="Embedding documents (local)",
                unit="doc",
                leave=False,
                dynamic_ncols=True,
                mininterval=0.2,
                disable=not show_progress,
            )
        ]

    def encode_query(self, text: str) -> EmbeddingOutput:
        return self._encode_single(text)


def create_embedder(
    backend: str = "auto",
    model_name: str = "BAAI/bge-m3",
    dense_dim: int = 1024,
    use_fp16: bool = False,
) -> BaseEmbedder:
    """Instantiate either BGE-M3 or the deterministic CPU multilingual fallback."""
    normalized = backend.strip().lower()
    if normalized == "auto":
        if importlib.util.find_spec("FlagEmbedding") is not None:
            return BGEM3Embedder(
                model_name=model_name,
                dense_dim=dense_dim,
                use_fp16=use_fp16,
            )
        return LocalMultilingualEmbedder(dense_dim=dense_dim)
    if normalized == "bge_m3":
        return BGEM3Embedder(
            model_name=model_name,
            dense_dim=dense_dim,
            use_fp16=use_fp16,
        )
    if normalized == "local_fallback":
        return LocalMultilingualEmbedder(dense_dim=dense_dim)
    raise ValueError(
        f"Unknown embedding backend {backend!r}; expected 'auto', 'bge_m3', or 'local_fallback'"
    )
