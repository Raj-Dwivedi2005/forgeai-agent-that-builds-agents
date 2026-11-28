# ForgeAI Architecture

## Overview
ForgeAI ("The Agent That Builds Agents") is an autonomous, domain-agnostic agent factory built around a **verify-first, distrust-the-pipeline** philosophy. Given a short brief and an arbitrary folder of documents (`PDF`, `TXT`, `MD`, `CSV`, `DOCX`), it interviews the requester, verifies groundability, synthesizes a declarative agent (`agent.yaml`), auto-generates and verifies an evaluation suite, calibrates a bias-defended judge, and iterates via targeted critic-optimizer patches until evals pass or the budget runs out.

## Pipeline Flow

```mermaid
flowchart TD
    A[Brief + Document Folder] --> B[Ingestion & Chunking<br/>PDF, TXT, MD, CSV, DOCX]
    B --> C[Intake Interviewer<br/>Interactive or --non-interactive]
    C --> D[Groundability Guard<br/>Topic Retrieval & Coverage Score]
    D -->|Unsupported Gaps| E[Flag & Add to must_refuse]
    D -->|Supported Topics| F[Agent Generator<br/>System Prompt + Tool Registry]
    E --> F
    F --> G[Eval Generator<br/>20+ Cases + Verbatim Fact Verifier]
    G --> H[Stratified Split<br/>dev 60% / holdout 40%]
    H --> I[Judge Calibration<br/>Planted Known-Good / Known-Bad]
    I --> J[Critic-Optimizer Loop<br/>Max 3 Iterations on dev]
    J --> K{Dev Score Improved?}
    K -->|Yes| L[Accept Patch & Save agent_iter_k.yaml]
    K -->|No| M[Revert Patch]
    L --> N[Evaluate Final Agent on Untuned Holdout]
    M --> N
    N --> O[Honest report.md + scorecard.json + agent.yaml]
    O --> P[Generic Chat Runner: CLI & Streamlit UI]
```

## Core Design Principles

1. **One Pluggable LLM Layer (`forgeai/llm.py`)**:
   - Auto-detects local **Ollama** first and picks a generator model plus a **different model family** for the judge (`qwen2.5` vs `llama3.2`, etc.).
   - Falls back to **OpenAI-compatible** free tiers (Groq, Google AI Studio, Hugging Face Router) when `OPENAI_BASE_URL` + `OPENAI_API_KEY` (or `GROQ_API_KEY` / `GEMINI_API_KEY` / `HF_TOKEN`) are configured.
   - Supports `FORGEAI_PROVIDER=stub` for offline CI verification.
   - Every structured call requests JSON, validates with Pydantic v2, retries with `prompts/json_repair_v1.txt` up to 2 times, and falls back to a deterministic path.
   - Disk-caches responses keyed by `SHA256(model, prompt, params)` and enforces token/latency budgets.

2. **Hybrid Offline Retrieval (`forgeai/retrieval.py`)**:
   - Fuses BM25Okapi lexical scoring with `scikit-learn` word+bigram TF-IDF cosine similarity.
   - Exposes `chunk_size`, `chunk_overlap`, `top_k`, and `hybrid_weight` for targeted optimizer tuning.

3. **Rule-Assisted + Justified Tool Selection (`forgeai/tools/registry.py`)**:
   - Tools in `registry.json`: `csv_lookup`, `calculator` (AST-safe, no `eval`), `open_meteo_weather`, `current_date`.
   - Deterministic domain screening prevents irrelevant tools (e.g., `open_meteo_weather` is blocked for HR briefs), and attached tools require a specific one-line LLM justification.

4. **Deterministic-First, Bias-Defended Judge (`forgeai/judge.py`)**:
   - Checks refusal correctness, cited source match, fuzzy key-fact match, and numeric grounding (numbers in answers must appear in retrieved context or tool outputs) before calling any LLM judge.
   - Defends against **position bias** (pointwise rubric), **self-preference** (cross-family judge model), and **verbosity bias** (binary rubric items ignoring answer length).
   - Runs a 6-sample planted calibration check on every factory run.
