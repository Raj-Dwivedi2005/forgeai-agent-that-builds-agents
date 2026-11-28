# ForgeAI Architectural & Design Decisions

This document records autonomous engineering decisions made while building ForgeAI.

## D1. Pluggable LLM Client & Cross-Family Judge Selection
- **Decision**: Route all LLM calls through `forgeai/llm.py` supporting `ollama`, `openai_compat` (Groq / Google AI Studio / Hugging Face / any OpenAI-compatible API), and `stub` (for deterministic CI testing), with `auto` discovery order:
  1. Explicit `FORGEAI_PROVIDER` if not `auto`.
  2. Probe local Ollama (`OLLAMA_BASE_URL/api/tags`); pick a generator model (preferring `qwen2.5` / `llama3.2` / `mistral` / `phi` / first non-judge model) and a **different model family** for the judge whenever >=2 families are installed. If only one family is installed locally, log an explicit warning in `report.md` and `decisions`.
  3. Fall back to `openai_compat` if `OPENAI_API_KEY` (or provider-specific key like `GROQ_API_KEY` / `GEMINI_API_KEY` / `HF_TOKEN`) is set.
- **Why**: Guarantees local-first open-model execution, free hosted fallback when local Ollama is unavailable, and enforces the cross-family judge constraint automatically.

## D2. Structured Output Repair + Deterministic Fallback
- **Decision**: Every structured LLM call goes through `LLMClient.complete_structured(prompt, schema, ...)`:
  1. Requests JSON mode (`format="json"` for Ollama, `response_format={"type": "json_object"}` when supported, plus explicit schema instructions).
  2. Strips markdown code fences and extracts the outermost `{...}` or `[...]` JSON payload.
  3. Validates via Pydantic v2. On failure, retries up to `max_repairs=2` using `prompts/json_repair_v1.txt` with the validation error and raw output.
  4. If all retries fail, invokes a caller-supplied deterministic fallback function and increments `fallback_count` in telemetry.
- **Why**: Small open models (3B-8B) frequently emit trailing commas, markdown fences, or missing fields.

## D3. Hybrid Retrieval (BM25 + TF-IDF Cosine) Without Heavy Vector DB Dependencies
- **Decision**: Implement a zero-external-service hybrid retriever (`forgeai/retrieval.py`) combining pure-Python BM25Okapi lexical scoring and `scikit-learn` char+word TF-IDF cosine similarity, fused with configurable `hybrid_weight` (`alpha * bm25_norm + (1 - alpha) * tfidf_norm`).
- **Why**: Runs offline, starts in milliseconds, needs no embedding model download or external vector DB server, is 100% deterministic and seedable, and exposes tunable parameters (`chunk_size`, `chunk_overlap`, `top_k`, `hybrid_weight`) directly to the critic-optimizer loop.

## D4. Document Ingestion with Resilient Fallbacks
- **Decision**: Support `.pdf`, `.txt`, `.md`, `.csv`, `.docx`. Use `pypdf` for PDFs (with a stdlib zlib stream fallback if `pypdf` cannot parse a malformed stream) and `python-docx` for DOCX (with a stdlib `zipfile` + `xml.etree.ElementTree` fallback). CSV files are indexed both as readable row-grouped text chunks (with column headers preserved on every chunk) and queried live via `csv_lookup` when the tool is attached. Empty, binary-corrupted, or whitespace-only files emit structured ingestion warnings rather than crashing.
- **Why**: Unattended evaluator folders often contain messy exports or empty files.

## D5. Deterministic-First Judge & Calibration
- **Decision**: Run deterministic checks before any LLM judge call:
  1. Refusal detection (`refused` flag + refusal phrase check).
  2. Cited source filename match against expected source(s).
  3. Fuzzy key-fact token/phrase coverage against expected key facts.
  4. Numeric grounding check: every significant number in the answer (excluding percentages/list indices when appropriate, and comparing normalized numeric values) must appear in the retrieved context or tool outputs.
  An LLM pointwise judge (`prompts/judge_pointwise_v1.txt`, binary rubric items) only evaluates semantic correctness/grounding on cases not already conclusively decided by deterministic checks, and every run calibrates the judge against planted known-good and known-bad answers.
- **Why**: Minimizes latency, mitigates position and verbosity bias, and measures judge reliability honestly.

## D6. Targeted Critic-Optimizer Patches with Rollback
- **Decision**: Classify every failing dev case into exactly one of `{retrieval_miss, prompt_defect, hallucination, wrong_refusal}` deterministically first, select a single targeted patch targeting the dominant failure category, evaluate on the `dev` split, and revert if `dev_score` does not strictly improve. Never tune on `holdout`.
- **Why**: Prevents destructive full-regeneration drift and overfitting to evaluation cases.
