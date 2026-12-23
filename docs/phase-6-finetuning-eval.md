# Phase 6 — Fine-Tuning & Release Evaluation

**Timeline:** Weeks 11–12  
**Goal:** Run a controlled **LoRA / QLoRA** experiment on Google Colab using verified mother-only responses and deploy it **only** if it measurably beats RAG + personality prompting.

---

## Architecture

```mermaid
flowchart LR
    V["Verified conversations.jsonl<br/>(mother-only assistant targets)"] --> PREP["Clean, Deduplicate,<br/>Balance ta / en / ta-en"]
    PREP --> COLAB["Colab GPU (04_lora_finetuning.ipynb)<br/>Base LLM + 4-bit QLoRA<br/>(PEFT + TRL)"]
    COLAB --> AD["Versioned LoRA Adapter"]
    EVAL["Fixed 100-200 Question<br/>Evaluation Suite"] --> E1["Exp 1: Base LLM +<br/>personality.yaml"]
    EVAL --> E2["Exp 2: Base LLM +<br/>Hybrid RAG + personality"]
    EVAL --> E3["Exp 3: LoRA LLM +<br/>Hybrid RAG + personality"]
    AD --> E3
    E1 & E2 & E3 --> GATE{"Deploy Gate:<br/>Does Exp 3 beat Exp 2?"}
    GATE -->|Yes| SHIP["Deploy Exp 3"]
    GATE -->|No| KEEP["Keep Exp 2"]
```

## Controlled Experiments

Use the **exact same 100–200 evaluation questions** (`data/evaluation/`) across all three runs:

| Experiment | Configuration | Purpose |
| :--- | :--- | :--- |
| **Experiment 1 (Baseline)** | Base multilingual LLM + `personality.yaml` | Style baseline without memory |
| **Experiment 2 (RAG)** | Base LLM + Hybrid RAG + `personality.yaml` | Grounded memory baseline |
| **Experiment 3 (Fine-Tuned)** | QLoRA-adapted LLM + Hybrid RAG + `personality.yaml` | Test whether fine-tuning improves naturalness & style |

## Fine-Tuning Data Rules & Starter Config
- **Strict target rule:** Only **verified `mother` turns** may be used as `assistant` training targets. Never train on `son` messages or unverified ASR output.
- Balance Tamil, English, and Tamil-English mixed examples; remove duplicates and noisy fragments.
- Recommended starter config (Google Colab T4/L4/A100):
  - Stack: Hugging Face `transformers`, `peft`, `trl`, `bitsandbytes`
  - Quantization: 4-bit NF4 (`QLoRA`)
  - Adapter: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`
  - Epochs: `2–3` (monitor validation loss to avoid overfitting small personal datasets)

## Evaluation Metrics

| Component | Metrics |
| :--- | :--- |
| **ASR** | WER, CER (Tamil, English, mixed) |
| **Diarization** | Diarization Error Rate (2-speaker calls) |
| **RAG** | Recall@K, MRR, source citation accuracy |
| **LLM** | Groundedness, factual consistency, hallucination rate on unanswerable queries |
| **Personality** | Human-rated communication-style similarity |
| **Voice** | Pronunciation, speaker similarity, naturalness, code-switching |
| **App** | End-to-end latency, error rate |

## Deploy Gate & Release Checklist
- **Deploy gate:** Ship Experiment 3 *only* if it outperforms Experiment 2 on groundedness and Tamil-English style without increasing hallucinated memories.
- Document final chosen models (ASR, embeddings, LLM, optional LoRA version, TTS) and evaluation scores.
- Verify raw audio remains untouched, `.env` and `data/` remain gitignored, and AI disclosures appear in both text and audio UI.
