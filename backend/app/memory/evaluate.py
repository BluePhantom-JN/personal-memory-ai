"""Retrieval evaluation harness and synthetic multilingual benchmark for Mother AI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field
from tqdm import tqdm

from app.core.config import Settings, get_settings
from app.ingestion.dataset_validator import load_jsonl
from app.memory.loader import load_into_manager
from app.memory.memory_manager import MemoryManager
from app.schemas.memory import (
    ConversationRecord,
    MemoryRecord,
    MemoryType,
    SearchFilters,
    SegmentRecord,
)


class EvalQuestion(BaseModel):
    """Schema for a single retrieval benchmark question in `retrieval_test.jsonl`."""

    model_config = ConfigDict(extra="ignore")

    query_id: str
    query: str
    language: Literal["ta", "en", "ta-en", "unanswerable", "never_happened", "smalltalk"]
    answerable: bool = True
    expected_conversation_ids: list[str] = Field(default_factory=list)
    expected_segment_ids: list[str] = Field(default_factory=list)
    filters: dict[str, Any] | None = None


def _make_turn(
    segment_id: str,
    conversation_id: str,
    turn_index: int,
    speaker: str,
    text: str,
    language: str,
    *,
    source_type: str = "whatsapp",
    date: str = "12/05/24",
    time: str = "9:00 am",
) -> SegmentRecord:
    return SegmentRecord(
        segment_id=segment_id,
        conversation_id=conversation_id,
        turn_index=turn_index,
        source_file=f"synthetic_{conversation_id}.txt",
        source_type=source_type,
        speaker=speaker,
        date=date,
        time=time,
        text_original=text,
        language=language,
        verified=True,
        memory_type=MemoryType.VERIFIED,
    )


def _make_conv(
    conversation_id: str,
    language: str,
    message_count: int,
    topic: str,
    *,
    source_type: str = "whatsapp",
    date: str = "12/05/24",
) -> ConversationRecord:
    return ConversationRecord(
        conversation_id=conversation_id,
        source_file=f"synthetic_{conversation_id}.txt",
        source_type=source_type,
        language=language,
        date=date,
        speakers=["mother", "son"],
        message_count=message_count,
        verified=True,
        memory_type=MemoryType.VERIFIED,
        topic=topic,
    )


def build_synthetic_benchmark_corpus() -> tuple[
    list[ConversationRecord], list[SegmentRecord], list[MemoryRecord]
]:
    """Build a 100% synthetic, non-personal multilingual benchmark corpus.

    Includes cross-lingual semantic conversations, exact-keyword/code-switched
    conversations, and topic distractors so dense, sparse, and RRF hybrid search
    can be compared fairly under identical conditions.
    """
    specs: list[tuple[str, str, str, list[tuple[str, str]]]] = [
        # 1. Tamil breakfast & sambar cooking (no English tokens)
        (
            "syn_ta_food_01",
            "ta",
            "breakfast_cooking",
            [
                ("son", "காலை உணவு என்ன சமையல் செய்தீர்கள்?"),
                ("mother", "இன்று இட்லி மற்றும் சூடான சாம்பார் சமைத்தேன்."),
                ("son", "சாதம் மதியம் செய்யலாமா?"),
                ("mother", "மதியம் ரசம் சாதம் மற்றும் உருளைக்கிழங்கு பொரியல்."),
            ],
        ),
        # 2. English health checkup & clinic (no Tamil tokens)
        (
            "syn_en_health_01",
            "en",
            "clinic_checkup",
            [
                ("mother", "Did you visit the clinic for your fever checkup today?"),
                ("son", "Yes, the doctor checked my cough and gave a prescription."),
                ("mother", "Remember to take the medicine tablets after dinner."),
                ("son", "Sure, I picked up the tablets from the pharmacy already."),
            ],
        ),
        # 3. English college exam preparation (no Tamil tokens)
        (
            "syn_en_study_01",
            "en",
            "exam_preparation",
            [
                ("mother", "How is your university exam preparation going this week?"),
                ("son", "I finished reading two textbooks and solved sample test papers."),
                ("mother", "Take short breaks so your study focus stays sharp for good marks."),
                ("son", "My class assignment is also submitted before the deadline."),
            ],
        ),
        # 4. Tamil train journey & ticket (no English tokens)
        (
            "syn_ta_travel_01",
            "ta",
            "train_journey",
            [
                ("son", "நாளை ரயில் பயணம் எப்போது தொடங்கும்?"),
                ("mother", "காலை ஆறு மணிக்கு நிலையம் செல்ல டிக்கெட் எடுத்தாச்சு."),
                ("son", "பயண பை தயாராக இருக்கிறதா?"),
                ("mother", "எல்லாம் தயார், நேரத்திற்கு கிளம்பி விடலாம்."),
            ],
        ),
        # 5. Tamil-English office project interview (mixed)
        (
            "syn_taen_career_01",
            "ta-en",
            "career_interview",
            [
                ("mother", "நாளை office project review meeting எப்போது?"),
                ("son", "காலை ten மணிக்கு manager உடன் interview discussion இருக்கு."),
                ("mother", "Resume மற்றும் notes எல்லாம் தயார் செய்து வைத்தாயா?"),
                ("son", "ஆமாம், presentation slide decks ready பண்ணிட்டேன்."),
            ],
        ),
        # 6. Tamil weather & monsoon rain (no English tokens)
        (
            "syn_ta_weather_01",
            "ta",
            "monsoon_weather",
            [
                ("mother", "வெளியே பலத்த மழை மற்றும் காற்று வீசுகிறது."),
                ("son", "அலுவலகம் போகும்போது குடை எடுத்துச் செல்கிறேன்."),
                ("mother", "வானிலை குளிர் அதிகமாக இருப்பதால் கவனமாக போ."),
                ("son", "சரி, மழை நின்ற பிறகு திரும்பி வருகிறேன்."),
            ],
        ),
        # 7. English grocery & vegetable shopping (no Tamil tokens)
        (
            "syn_en_shopping_01",
            "en",
            "grocery_market",
            [
                ("mother", "Did you buy fresh vegetables from the market this morning?"),
                ("son", "Yes, I bought tomatoes, onions, and grocery items at a fair price."),
                ("mother", "Keep the grocery bill in the kitchen drawer for monthly expense."),
                ("son", "Done, and I also paid the electricity bill online."),
            ],
        ),
        # 8. Tamil temple festival & lamp prayer (no English tokens)
        (
            "syn_ta_festival_01",
            "ta",
            "temple_festival",
            [
                ("mother", "பண்டிகை நாளில் கோவில் விளக்கு பூஜை காலை ஏழு மணிக்கு."),
                ("son", "திருவிழா இனிப்பு வகைகள் வீட்டில் செய்கிறோமா?"),
                ("mother", "ஆமாம், சர்க்கரை பொங்கல் மற்றும் எள்ளு உருண்டை செய்கிறோம்."),
                ("son", "விடுமுறை நாளில் அனைவரும் கோயிலுக்கு செல்லலாம்."),
            ],
        ),
        # 9. Rare-identifier Tamil heritage snack & town (keyword-focused, zero concept anchors)
        (
            "syn_ta_rare_01",
            "ta",
            "regional_craft",
            [
                ("son", "கும்பகோணம் பாரம்பரிய பித்தளை குத்துவிளக்கு எங்கே கிடைக்கும்?"),
                ("mother", "கும்பகோணம் கடைவீதியில் பழைய கலைக்கூடம் உள்ளது."),
                ("son", "கற்பூரவள்ளி இலை மற்றும் பஞ்சாமிர்தம் கூட வாங்க வேண்டுமா?"),
                ("mother", "ஆமாம், கற்பூரவள்ளி செடி தோட்டத்திற்கு நல்லது."),
            ],
        ),
        # 10. Rare-identifier Tanglish / code-switched hardware & train code (keyword-focused)
        (
            "syn_taen_rare_02",
            "ta-en",
            "parcel_tracking",
            [
                ("son", "Kurinji Express parcel counter B17 token எங்கே கொடுக்கிறார்கள்?"),
                ("mother", "Platform 7B அருகே B17 parcel window இருக்கும்."),
                ("son", "Ponnambalam uncle சொன்ன wooden box code T204 சரியா?"),
                ("mother", "ஆமாம் T204 receipt எடுத்துப் போய் வாங்கிக்கொள்."),
            ],
        ),
        # 11. Rare-identifier English neighborhood & appliance (keyword-focused)
        (
            "syn_en_rare_03",
            "en",
            "appliance_service",
            [
                ("son", "Did the Velachery technician inspect the Voltas stabilizer today?"),
                ("mother", "Yes, technician Raghavan replaced the copper relay coil."),
                ("son", "Is the warranty card serial Z8841 stamped properly?"),
                ("mother", "Yes, Z8841 is filed inside the blue binder."),
            ],
        ),
        # 12. Hybrid-synergy conversation: Vellore + clinic checkup (shares concept + specific city)
        (
            "syn_en_hybrid_01",
            "en",
            "vellore_clinic",
            [
                ("mother", "What time is the Vellore clinic checkup tomorrow?"),
                ("son", "Dr. Natarajan scheduled the blood test at 9:30 am."),
                ("mother", "Bring the previous prescription folder and water bottle."),
                ("son", "Everything is packed in the grey shoulder bag."),
            ],
        ),
        # 13. Distractor A: travel + Vellore (competes on "Vellore" in sparse, NOT health)
        (
            "syn_en_distractor_travel_01",
            "en",
            "vellore_bus_trip",
            [
                ("son", "I took the Vellore highway bus from Koyambedu station."),
                ("mother", "Did the Vellore bypass traffic delay your bus journey?"),
                ("son", "Only twenty minutes near the Vellore toll plaza."),
                ("mother", "Text me once you reach the Vellore hostel gate."),
            ],
        ),
        # 14. Distractor B: general health checkup (competes on health concept in dense, NOT Vellore)
        (
            "syn_en_distractor_health_02",
            "en",
            "dental_clinic",
            [
                ("mother", "How did the routine clinic checkup with the doctor go?"),
                ("son", "The doctor said the medicine worked and no fever remains."),
                ("mother", "Still finish the tablet course and stay healthy."),
                ("son", "Yes, I will visit the clinic again next month for follow-up."),
            ],
        ),
        # 15. Hybrid-synergy Tamil conversation: Madurai + சமையல் / மல்லிகை
        (
            "syn_ta_hybrid_02",
            "ta",
            "madurai_kitchen",
            [
                ("mother", "மதுரை மல்லிகை மற்றும் ஜிகர்தண்டா செய்முறை பார்த்தாயா?"),
                ("son", "ஆமாம், பாதாம் பிசின் மற்றும் பால் சமையல் குறிப்பு எழுதினேன்."),
                ("mother", "மதுரை மாமா அனுப்பிய மிளகாய் பொடி மிகவும் ருசி."),
                ("son", "இரவு உணவிற்கு தோசையுடன் அதை சாப்பிடலாம்."),
            ],
        ),
        # 16. Distractor C: Tamil travel to Madurai (competes on Madurai token, not food)
        (
            "syn_ta_distractor_03",
            "ta",
            "madurai_trip",
            [
                ("son", "மதுரை பேருந்து நிலையம் எப்போது சென்றீர்கள்?"),
                ("mother", "மதுரை ரயில் நேரம் மாறியதால் மதுரை பஸ் எடுத்தோம்."),
                ("son", "மதுரை வண்டி சீக்கிரம் வந்துவிட்டதா?"),
                ("mother", "ஆமாம் மதுரை வழி பயணம் சுகமாக இருந்தது."),
            ],
        ),
        # 17. Sleep & morning routine (Tamil-English mixed)
        (
            "syn_taen_sleep_01",
            "ta-en",
            "sleep_routine",
            [
                ("mother", "நேற்று night எத்தனை மணிக்கு sleep பண்ணினாய்?"),
                ("son", "Collab notes முடித்துவிட்டு twelve மணிக்கு படுத்தேன், morning tired ஆக இருக்கு."),
                ("mother", "இன்று சீக்கிரம் rest எடுத்துக்கொள், late ஆக தூங்காதே."),
                ("son", "சரி, ten மணிக்கு bed போகிறேன்."),
            ],
        ),
        # 18. Family phone call & care advice (English + Tamil)
        (
            "syn_taen_family_01",
            "ta-en",
            "family_call",
            [
                ("mother", "அப்பா மற்றும் பாட்டி phone call செய்தார்கள், எல்லோரும் நலம்."),
                ("son", "Grandfather வீட்டு garden photos whatsapp இல் அனுப்பினார்களா?"),
                ("mother", "ஆமாம், next week family visit plan பண்ணலாம் என்று பேசினார்கள்."),
                ("son", "ரொம்ப சந்தோஷம், weekend இல் video call பேசலாம்."),
            ],
        ),
    ]

    conversations: list[ConversationRecord] = []
    segments: list[SegmentRecord] = []

    for conv_id, lang, topic, turns in specs:
        conversations.append(
            _make_conv(conv_id, lang, len(turns), topic)
        )
        for idx, (speaker, text) in enumerate(turns):
            segments.append(
                _make_turn(
                    segment_id=f"{conv_id}_seg_{idx + 1:02d}",
                    conversation_id=conv_id,
                    turn_index=idx,
                    speaker=speaker,
                    text=text,
                    language=lang,
                )
            )

    memories = [
        MemoryRecord(
            memory_id="syn_mem_01",
            category="routine",
            description="Kumbakonam brass lamp and karpooravalli garden notes",
            people=["mother", "son"],
            source_conversation="syn_ta_rare_01",
            source_segments=["syn_ta_rare_01_seg_01", "syn_ta_rare_01_seg_04"],
            memory_type=MemoryType.VERIFIED,
            confidence=1.0,
            language="ta",
            date="12/05/24",
        ),
        MemoryRecord(
            memory_id="syn_mem_02",
            category="health",
            description="Vellore Dr. Natarajan blood test schedule at 9:30 am",
            people=["mother", "son"],
            source_conversation="syn_en_hybrid_01",
            source_segments=["syn_en_hybrid_01_seg_01", "syn_en_hybrid_01_seg_02"],
            memory_type=MemoryType.VERIFIED,
            confidence=1.0,
            language="en",
            date="12/05/24",
        ),
    ]

    return conversations, segments, memories


def generate_synthetic_eval_questions() -> list[EvalQuestion]:
    """Generate 60 synthetic evaluation questions (15 ta, 15 en, 15 ta-en, 15 unanswerable)."""
    questions: list[EvalQuestion] = [
        # ---------------- 15 Tamil (ta) ----------------
        # Cross-lingual / semantic (dense succeeds, sparse has 0 exact overlap)
        EvalQuestion(
            query_id="eval_ta_01",
            query="மருத்துவமனை காய்ச்சல் மாத்திரை சிகிச்சை",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_en_health_01"],
            expected_segment_ids=["syn_en_health_01_seg_01", "syn_en_health_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_ta_02",
            query="கல்லூரி தேர்வு புத்தகம் மதிப்பெண்",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_en_study_01"],
            expected_segment_ids=["syn_en_study_01_seg_01", "syn_en_study_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_ta_03",
            query="கடை சந்தை காய்கறி பணம்",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_en_shopping_01"],
            expected_segment_ids=["syn_en_shopping_01_seg_01", "syn_en_shopping_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_ta_04",
            query="தூக்கம் ஓய்வு களைப்பு",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_taen_sleep_01"],
            expected_segment_ids=["syn_taen_sleep_01_seg_02", "syn_taen_sleep_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_ta_05",
            query="வேலை அலுவலகம் நேர்முகத் தேர்வு",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_taen_career_01"],
            expected_segment_ids=["syn_taen_career_01_seg_01", "syn_taen_career_01_seg_02"],
        ),
        # Exact Tamil rare words (sparse succeeds, dense misses threshold or ranks lower)
        EvalQuestion(
            query_id="eval_ta_06",
            query="பஞ்சாமிர்தம் கற்பூரவள்ளி",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_rare_01"],
            expected_segment_ids=["syn_ta_rare_01_seg_03", "syn_ta_rare_01_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_ta_07",
            query="குத்துவிளக்கு கலைக்கூடம்",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_rare_01"],
            expected_segment_ids=["syn_ta_rare_01_seg_01", "syn_ta_rare_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_ta_08",
            query="கும்பகோணம் பித்தளை",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_rare_01"],
            expected_segment_ids=["syn_ta_rare_01_seg_01"],
        ),
        EvalQuestion(
            query_id="eval_ta_09",
            query="பொங்கல் உருண்டை சர்க்கரை",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_festival_01"],
            expected_segment_ids=["syn_ta_festival_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_ta_10",
            query="உருளைக்கிழங்கு பொரியல் இட்லி",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_food_01"],
            expected_segment_ids=["syn_ta_food_01_seg_02", "syn_ta_food_01_seg_04"],
        ),
        # Hybrid-synergy Tamil queries
        EvalQuestion(
            query_id="eval_ta_11",
            query="மதுரை ஜிகர்தண்டா பாதாம் சமையல்",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_hybrid_02"],
            expected_segment_ids=["syn_ta_hybrid_02_seg_01", "syn_ta_hybrid_02_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_ta_12",
            query="மதுரை மிளகாய் ருசி தோசை",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_hybrid_02"],
            expected_segment_ids=["syn_ta_hybrid_02_seg_03", "syn_ta_hybrid_02_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_ta_13",
            query="மதுரை ரயில் பேருந்து பயணம்",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_distractor_03"],
            expected_segment_ids=["syn_ta_distractor_03_seg_01", "syn_ta_distractor_03_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_ta_14",
            query="காலை இட்லி சாம்பார் ரசம்",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_food_01"],
            expected_segment_ids=["syn_ta_food_01_seg_02", "syn_ta_food_01_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_ta_15",
            query="பலத்த மழை குடை வானிலை",
            language="ta",
            answerable=True,
            expected_conversation_ids=["syn_ta_weather_01"],
            expected_segment_ids=["syn_ta_weather_01_seg_01", "syn_ta_weather_01_seg_02"],
        ),
        # ---------------- 15 English (en) ----------------
        # Cross-lingual / semantic (dense succeeds, sparse has 0 overlap)
        EvalQuestion(
            query_id="eval_en_01",
            query="breakfast lunch rice meal cooking",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_ta_food_01"],
            expected_segment_ids=["syn_ta_food_01_seg_01", "syn_ta_food_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_02",
            query="train ticket station trip luggage",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_ta_travel_01"],
            expected_segment_ids=["syn_ta_travel_01_seg_01", "syn_ta_travel_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_03",
            query="heavy rain wind umbrella climate",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_ta_weather_01"],
            expected_segment_ids=["syn_ta_weather_01_seg_01", "syn_ta_weather_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_04",
            query="temple prayer festival sweets holiday",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_ta_festival_01"],
            expected_segment_ids=["syn_ta_festival_01_seg_01", "syn_ta_festival_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_05",
            query="family parents grandmother phone call",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_taen_family_01"],
            expected_segment_ids=["syn_taen_family_01_seg_01", "syn_taen_family_01_seg_03"],
        ),
        # Exact rare identifiers / tokens (sparse succeeds, dense misses threshold)
        EvalQuestion(
            query_id="eval_en_06",
            query="Voltas Velachery Raghavan",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_rare_03"],
            expected_segment_ids=["syn_en_rare_03_seg_01", "syn_en_rare_03_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_07",
            query="Z8841 binder warranty",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_rare_03"],
            expected_segment_ids=["syn_en_rare_03_seg_03", "syn_en_rare_03_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_en_08",
            query="Ponnambalam T204 wooden",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_taen_rare_02"],
            expected_segment_ids=["syn_taen_rare_02_seg_03", "syn_taen_rare_02_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_en_09",
            query="Kurinji B17 7B",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_taen_rare_02"],
            expected_segment_ids=["syn_taen_rare_02_seg_01", "syn_taen_rare_02_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_10",
            query="Koyambedu hostel toll",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_distractor_travel_01"],
            expected_segment_ids=[
                "syn_en_distractor_travel_01_seg_01",
                "syn_en_distractor_travel_01_seg_04",
            ],
        ),
        # Hybrid-synergy English queries
        EvalQuestion(
            query_id="eval_en_11",
            query="Vellore clinic checkup prescription",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_hybrid_01"],
            expected_segment_ids=["syn_en_hybrid_01_seg_01", "syn_en_hybrid_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_en_12",
            query="Vellore Natarajan blood clinic",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_hybrid_01"],
            expected_segment_ids=["syn_en_hybrid_01_seg_01", "syn_en_hybrid_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_en_13",
            query="Vellore highway bus station",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_distractor_travel_01"],
            expected_segment_ids=["syn_en_distractor_travel_01_seg_01"],
        ),
        EvalQuestion(
            query_id="eval_en_14",
            query="tomatoes onions grocery bill",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_shopping_01"],
            expected_segment_ids=["syn_en_shopping_01_seg_02", "syn_en_shopping_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_en_15",
            query="textbooks assignment exam marks",
            language="en",
            answerable=True,
            expected_conversation_ids=["syn_en_study_01"],
            expected_segment_ids=["syn_en_study_01_seg_02", "syn_en_study_01_seg_04"],
        ),
        # ---------------- 15 Tamil-English Mixed (ta-en) ----------------
        # Cross-lingual / semantic (dense succeeds, sparse has 0 overlap)
        EvalQuestion(
            query_id="eval_taen_01",
            query="உணவு lunch சமையல் breakfast",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_ta_food_01"],
            expected_segment_ids=["syn_ta_food_01_seg_01", "syn_ta_food_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_taen_02",
            query="மருத்துவம் clinic காய்ச்சல் medicine",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_en_health_01"],
            expected_segment_ids=["syn_en_health_01_seg_01", "syn_en_health_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_taen_03",
            query="படிப்பு exam தேர்வு marks",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_en_study_01"],
            expected_segment_ids=["syn_en_study_01_seg_01", "syn_en_study_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_taen_04",
            query="பண்டிகை temple பூஜை festival",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_ta_festival_01"],
            expected_segment_ids=["syn_ta_festival_01_seg_01", "syn_ta_festival_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_taen_05",
            query="காய்கறி market செலவு grocery",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_en_shopping_01"],
            expected_segment_ids=["syn_en_shopping_01_seg_01", "syn_en_shopping_01_seg_03"],
        ),
        # Exact mixed / Tanglish tokens (sparse succeeds, dense misses threshold)
        EvalQuestion(
            query_id="eval_taen_06",
            query="Kurinji parcel இடம் B17",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_taen_rare_02"],
            expected_segment_ids=["syn_taen_rare_02_seg_01", "syn_taen_rare_02_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_taen_07",
            query="Ponnambalam box ரசீது T204",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_taen_rare_02"],
            expected_segment_ids=["syn_taen_rare_02_seg_03", "syn_taen_rare_02_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_taen_08",
            query="Velachery Voltas பொருள் Raghavan",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_en_rare_03"],
            expected_segment_ids=["syn_en_rare_03_seg_01", "syn_en_rare_03_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_taen_09",
            query="கும்பகோணம் lamp கற்பூரவள்ளி brass",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_ta_rare_01"],
            expected_segment_ids=["syn_ta_rare_01_seg_01", "syn_ta_rare_01_seg_04"],
        ),
        EvalQuestion(
            query_id="eval_taen_10",
            query="ஜிகர்தண்டா பாதாம் Madurai recipe",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_ta_hybrid_02"],
            expected_segment_ids=["syn_ta_hybrid_02_seg_01", "syn_ta_hybrid_02_seg_02"],
        ),
        # Hybrid-synergy ta-en queries
        EvalQuestion(
            query_id="eval_taen_11",
            query="நாளை office project interview",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_taen_career_01"],
            expected_segment_ids=["syn_taen_career_01_seg_01", "syn_taen_career_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_taen_12",
            query="Vellore clinic checkup நாளை",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_en_hybrid_01"],
            expected_segment_ids=["syn_en_hybrid_01_seg_01"],
        ),
        EvalQuestion(
            query_id="eval_taen_13",
            query="night sleep படுத்தேன் morning rest",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_taen_sleep_01"],
            expected_segment_ids=["syn_taen_sleep_01_seg_01", "syn_taen_sleep_01_seg_03"],
        ),
        EvalQuestion(
            query_id="eval_taen_14",
            query="அப்பா பாட்டி garden whatsapp",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_taen_family_01"],
            expected_segment_ids=["syn_taen_family_01_seg_01", "syn_taen_family_01_seg_02"],
        ),
        EvalQuestion(
            query_id="eval_taen_15",
            query="மதுரை பேருந்து traffic bus",
            language="ta-en",
            answerable=True,
            expected_conversation_ids=["syn_ta_distractor_03"],
            expected_segment_ids=["syn_ta_distractor_03_seg_01", "syn_ta_distractor_03_seg_02"],
        ),
        # ---------------- 15 Unanswerable ----------------
        EvalQuestion(
            query_id="eval_unans_01",
            query="quantum astrophysics telescope nebula",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_02",
            query="antarctic penguin submarine glacier",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_03",
            query="blockchain cryptography mining validator",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_04",
            query="scuba diving coral reef shark",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_05",
            query="volcano magma tectonic eruption",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_06",
            query="சனி கிரகம் விண்கலம் செயற்கைக்கோள்",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_07",
            query="பனிமலை துருவக் கரடி பனிச்சறுக்கு",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_08",
            query="ஆழ்கடல் நீர்மூழ்கி கப்பல் பவளப்பாறை",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_09",
            query="அணுக்கரு இயற்பியல் நியூட்ரான் உலை",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_10",
            query="கணினி சிப் குறைக்கடத்தி சிலிக்கான்",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_11",
            query="விண்வெளி astronaut satellite rocket",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_12",
            query="பனிப்பாறை glacier alpine skiing",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_13",
            query="டைனோசர் fossil jurassic museum",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_14",
            query="chess grandmaster checkmate tournament",
            language="unanswerable",
            answerable=False,
        ),
        EvalQuestion(
            query_id="eval_unans_15",
            query="archery olympic stadium medal",
            language="unanswerable",
            answerable=False,
        ),
    ]
    return questions


def write_eval_dataset(path: Path, questions: Sequence[EvalQuestion]) -> Path:
    """Write evaluation questions to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(q.model_dump(mode="json"), ensure_ascii=False) + "\n")
    return path


def load_eval_dataset(path: Path, *, show_progress: bool = False) -> list[EvalQuestion]:
    """Load evaluation questions from a JSONL file."""
    rows = load_jsonl(path, show_progress=show_progress)
    return [EvalQuestion.model_validate(row) for row in rows]


def _is_relevant_hit(result: Any, question: EvalQuestion) -> bool:
    expected_convs = set(question.expected_conversation_ids)
    expected_segs = set(question.expected_segment_ids)

    if result.conversation_id in expected_convs:
        return True
    result_segs = set(result.segment_ids or [])
    if result.segment_id:
        result_segs.add(result.segment_id)
    return bool(result_segs & expected_segs)


def _count_indexed_points(manager: MemoryManager) -> int:
    qdrant = manager.qdrant
    if not qdrant.client.collection_exists(qdrant.collection_name):
        return 0
    return int(qdrant.client.count(qdrant.collection_name, exact=True).count)


def evaluate_retrieval(
    manager: MemoryManager,
    questions: Sequence[EvalQuestion | Mapping[str, Any]],
    *,
    top_k: int = 5,
    modes: Sequence[str] = ("hybrid", "dense", "keyword"),
    show_progress: bool = True,
) -> dict[str, Any]:
    """Evaluate Recall@5, MRR, and unanswerable abstention across retrieval modes.

    Raises `ValueError` if the indexed corpus is empty or `questions` is empty.
    """
    if _count_indexed_points(manager) <= 0:
        raise ValueError(
            "Cannot evaluate retrieval on an empty corpus (no indexed Qdrant chunks/memories)."
        )

    parsed_questions = [
        q if isinstance(q, EvalQuestion) else EvalQuestion.model_validate(dict(q))
        for q in questions
    ]
    if not parsed_questions:
        raise ValueError("Evaluation question list must not be empty.")

    mode_reports: dict[str, dict[str, Any]] = {}
    total_queries = len(modes) * len(parsed_questions)
    with tqdm(
        total=total_queries,
        desc="Evaluating retrieval",
        unit="query",
        dynamic_ncols=True,
        disable=not show_progress,
    ) as pbar:
        for mode in modes:
            recall_hits = 0
            mrr_sum = 0.0
            answerable_count = 0
            unanswerable_count = 0
            abstained_count = 0

            lang_stats: dict[str, dict[str, Any]] = {}

            for question in parsed_questions:
                pbar.set_postfix(
                    mode=mode,
                    lang=question.language,
                    refresh=False,
                )
                filters = (
                    SearchFilters.model_validate(question.filters)
                    if question.filters
                    else None
                )
                response = manager.search_memories(
                    query=question.query,
                    top_k=top_k,
                    mode=mode,
                    filters=filters,
                )

                lang_bucket = lang_stats.setdefault(
                    question.language,
                    {
                        "count": 0,
                        "answerable_count": 0,
                        "recall_hits": 0,
                        "mrr_sum": 0.0,
                        "unanswerable_count": 0,
                        "abstained_count": 0,
                    },
                )
                lang_bucket["count"] += 1

                if question.answerable:
                    answerable_count += 1
                    lang_bucket["answerable_count"] += 1

                    first_rank: int | None = None
                    for rank, res in enumerate(
                        response.results[:top_k] if response.relevant else [], start=1
                    ):
                        if _is_relevant_hit(res, question):
                            first_rank = rank
                            break

                    if first_rank is not None:
                        recall_hits += 1
                        mrr_sum += 1.0 / first_rank
                        lang_bucket["recall_hits"] += 1
                        lang_bucket["mrr_sum"] += 1.0 / first_rank
                else:
                    unanswerable_count += 1
                    lang_bucket["unanswerable_count"] += 1
                    if not response.relevant:
                        abstained_count += 1
                        lang_bucket["abstained_count"] += 1

                pbar.update(1)

            by_language: dict[str, dict[str, Any]] = {}
            for lang, bucket in lang_stats.items():
                entry: dict[str, Any] = {"count": bucket["count"]}
                if bucket["answerable_count"] > 0:
                    entry["recall_at_5"] = round(
                        bucket["recall_hits"] / bucket["answerable_count"], 4
                    )
                    entry["mrr"] = round(
                        bucket["mrr_sum"] / bucket["answerable_count"], 4
                    )
                if bucket["unanswerable_count"] > 0:
                    entry["abstention_rate"] = round(
                        bucket["abstained_count"] / bucket["unanswerable_count"], 4
                    )
                by_language[lang] = entry

            mode_reports[mode] = {
                "recall_at_5": round(recall_hits / answerable_count, 4)
                if answerable_count
                else 0.0,
                "mrr": round(mrr_sum / answerable_count, 4) if answerable_count else 0.0,
                "answerable_count": answerable_count,
                "unanswerable_count": unanswerable_count,
                "unanswerable_abstention_rate": round(
                    abstained_count / unanswerable_count, 4
                )
                if unanswerable_count
                else 1.0,
                "by_language": by_language,
            }

    comparison: dict[str, Any] = {}
    if "hybrid" in mode_reports:
        hyb = mode_reports["hybrid"]
        if "dense" in mode_reports:
            den = mode_reports["dense"]
            comparison["hybrid_beats_dense_recall"] = hyb["recall_at_5"] > den["recall_at_5"]
            comparison["hybrid_beats_dense_mrr"] = hyb["mrr"] > den["mrr"]
        if "keyword" in mode_reports:
            kw = mode_reports["keyword"]
            comparison["hybrid_beats_keyword_recall"] = hyb["recall_at_5"] > kw["recall_at_5"]
            comparison["hybrid_beats_keyword_mrr"] = hyb["mrr"] > kw["mrr"]

    return {
        "total_questions": len(parsed_questions),
        "top_k": top_k,
        "indexed_points": _count_indexed_points(manager),
        "modes": mode_reports,
        "comparison": comparison,
    }


def build_arg_parser(defaults: Settings) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Mother AI retrieval (Hybrid vs Dense vs Keyword)."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use the synthetic non-personal multilingual benchmark corpus and questions.",
    )
    parser.add_argument(
        "--generate-dataset",
        "--generate-synthetic-dataset",
        dest="generate_dataset",
        type=Path,
        default=None,
        help="Write the 60 synthetic evaluation questions to this JSONL path.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to evaluation JSONL dataset.",
    )
    parser.add_argument(
        "--curated-dir",
        type=Path,
        default=None,
        help="Optional curated JSONL directory to load before evaluating.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional JSON output path for the evaluation report.",
    )
    parser.add_argument(
        "--in-memory",
        action="store_true",
        help="Use InMemoryMongoStore and Qdrant :memory: instead of live services.",
    )
    parser.add_argument(
        "--embedding-backend",
        type=str,
        default=defaults.embedding_backend,
        choices=["auto", "bge_m3", "local_fallback"],
    )
    parser.add_argument("--top-k", type=int, default=defaults.retrieval_default_top_k)
    parser.add_argument("--mongodb-uri", type=str, default=defaults.mongodb_uri)
    parser.add_argument("--mongodb-db", type=str, default=defaults.mongodb_db_name)
    parser.add_argument("--qdrant-url", type=str, default=defaults.qdrant_url)
    parser.add_argument("--collection", type=str, default=defaults.qdrant_collection)
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    defaults = get_settings()
    parser = build_arg_parser(defaults)
    args = parser.parse_args(argv)

    use_in_memory = bool(args.in_memory or args.synthetic)
    runtime_settings = defaults.model_copy(
        update={
            "mongodb_uri": args.mongodb_uri,
            "mongodb_db_name": args.mongodb_db,
            "qdrant_url": args.qdrant_url,
            "qdrant_collection": args.collection,
            "embedding_backend": args.embedding_backend,
        }
    )

    questions: list[EvalQuestion]
    if args.generate_dataset is not None:
        questions = generate_synthetic_eval_questions()
        write_eval_dataset(args.generate_dataset, questions)
    elif args.dataset is not None:
        questions = load_eval_dataset(args.dataset, show_progress=True)
    elif args.synthetic:
        questions = generate_synthetic_eval_questions()
    else:
        default_dataset = defaults.evaluation_dir / "retrieval_test.jsonl"
        if not default_dataset.exists():
            raise FileNotFoundError(
                f"Evaluation dataset not found at {default_dataset}. "
                "Pass --synthetic or --dataset <path>."
            )
        questions = load_eval_dataset(default_dataset, show_progress=True)

    manager = MemoryManager.from_settings(
        runtime_settings,
        use_in_memory=use_in_memory,
    )
    try:
        if args.synthetic:
            conversations, segments, memories = build_synthetic_benchmark_corpus()
            manager.ingest_dataset(
                conversations=conversations,
                segments=segments,
                memories=memories,
                show_progress=True,
            )
        elif args.curated_dir is not None:
            load_into_manager(
                args.curated_dir,
                manager,
                recreate_collection=False,
                show_progress=True,
            )

        report = evaluate_retrieval(
            manager,
            questions,
            top_k=args.top_k,
            modes=("hybrid", "dense", "keyword"),
            show_progress=True,
        )
    finally:
        manager.close()

    if args.report_out is not None:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # Print metrics report ONLY — never print personal text.
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
