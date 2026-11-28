# ForgeAI -- The Agent That Builds Agents

**ForgeAI** is an autonomous, domain-agnostic **agent factory**. Given a short plain-English brief and an arbitrary folder of reference documents (`PDF`, `TXT`, `MD`, `CSV`, `DOCX`), it:
1. Interviews the requester (or records explicit assumptions in `--non-interactive` mode).
2. Audits whether the documents can actually support every requested topic (**Groundability Guard**).
3. Generates a declarative agent definition ([agent.yaml](runs/hr_policy/agent.yaml)) with system prompt, retrieval config, justified tools, and JSON output contract.
4. Auto-generates >=20 evaluation cases directly from the documents, verifies key facts verbatim/near-verbatim against cited sources, and splits into `dev` / `holdout`.
5. Calibrates a deterministic-first, bias-defended judge against 24 planted known-good/known-bad answers across 6 failure types.
6. Runs a targeted critic-optimizer loop on `dev` (accepting only improving patches, reverting others) and grades the final agent on the untuned `holdout` split.
7. Emits an honest [report.md](runs/hr_policy/report.md) stating what still fails and why.

> **Core philosophy**: *Distrust your own pipeline and build checks that catch it lying to you.*

---

## Run Results (Local Ollama: `qwen2.5:3b` Generator, `llama3.2:3b` Judge)

> **Honesty caveat**: All four corpora (`hr_policy`, `ship_spares`, `unseen_check`, `single_pdf_check`) were written by the same agent that built this system (via `samples/generate_samples.py`). The holdout sets are small (8-10 cases per run), so one wrong answer moves the score by 10-12 points. 100% holdout scores should be treated with appropriate suspicion. The one persistent failure is `hr_policy` dev (92.9%: 1 prompt-defect case that the optimizer did not fix across 3 iterations). Numbers below are read directly from each run's `scorecard.json` and `calibration.json`.

| Run | Corpus | Tools | Groundability Guard | Admitted (dev/holdout) | Dev (init -> final) | Holdout | Judge Calibration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`hr_policy`** | Shore HR (MD, TXT, PDF) | none | 6 supported, **2 unsupported flagged** (Cryptocurrency Salary, Stock Options) | 24 (14/10) | **92.9% -> 92.9%** (3 iters, optimizer reverted all patches) | **100.0%** (10/10) | **100.0%** (24/24) |
| **`ship_spares`** | Marine Spares (CSV, 2xPDF, DOCX) | csv_lookup, calculator | 7 supported, 0 unsupported | 20 (12/8) | **100.0% -> 100.0%** (0 iters needed) | **100.0%** (8/8) | **100.0%** (24/24) |
| **`unseen_check`** | Marine Robotics AUV Lab (MD, CSV, TXT) | calculator, csv_lookup | 6 supported, **1 unsupported flagged** (Booking Cutoff Rules) | 24 (14/10) | **100.0% -> 100.0%** (0 iters needed) | **100.0%** (10/10) | **100.0%** (24/24) |
| **`single_pdf_check`** | Public Library Circulation (single PDF) | none | 4 supported, 0 unsupported | 24 (15/9) | **86.7% -> 86.7%** (3 iters, optimizer reverted all patches) | **100.0%** (9/9) | **100.0%** (24/24) |

**Refusal accuracy**: 100.0% across all runs and splits (all out-of-scope questions refused, all answerable questions answered).

**Persistent failures**:
- `hr_policy` dev: 1 prompt-defect case (13/14 pass). The optimizer ran 3 iterations and reverted all patches because no patch improved the score.
- `single_pdf_check` dev: 2 prompt-defect cases (13/15 pass). Same situation -- 3 iterations reverted.

**Eval funnel** (generated -> failed_verification -> oos_dropped -> duplicates_removed -> capped -> admitted):

| Run | Generated | Failed verif | OOS dropped | Dedup removed | Capped | Admitted |
|---|---|---|---|---|---|---|
| `hr_policy` | 35 | 5 | 0 | 2 | 4 | 24 |
| `ship_spares` | 27 | 0 | 0 | 7 | 0 | 20 |
| `unseen_check` | 41 | 6 | 2 | 8 | 1 | 24 |
| `single_pdf_check` | 36 | 3 | 0 | 2 | 7 | 24 |

---

## Architecture

```mermaid
flowchart TD
    A["Brief + Docs Folder (PDF/TXT/MD/CSV/DOCX)"] --> B["Ingestion & Chunking (forgeai/ingestion.py)"]
    B --> C["Intake Interviewer (forgeai/intake.py)"]
    C --> D["Groundability Guard (forgeai/groundability.py)"]
    D -->|Unsupported Gaps| E["Flag & Add to must_refuse"]
    D -->|Supported Topics| F["Agent Generator + Tool Registry (forgeai/generator.py)"]
    E --> F
    F --> G["Eval Generator + Verbatim Fact Verifier (forgeai/evalgen.py)"]
    G --> H["Stratified Split: dev (60%) / holdout (40%)"]
    H --> I["Judge Calibration (24 Planted Checks across 6 Types)"]
    I --> J["Critic-Optimizer Loop (Max 3 Iters on dev)"]
    J --> K{"Dev Score Improved?"}
    K -->|Yes| L["Accept Patch & Save agent_iter_k.yaml"]
    K -->|No| M["Revert Patch"]
    L --> N["Evaluate Final Agent on Untuned Holdout"]
    M --> N
    N --> O["Honest report.md + scorecard.json + agent.yaml"]
    O --> P["Generic Chat Runner: CLI & Streamlit UI"]
```

---

## Installation

### Prerequisites
- Python **3.11+**
- **Option A (Default -- Local Ollama, zero API keys)**:
  1. Install Ollama from [ollama.com](https://ollama.com/download).
  2. Pull two **different model families** (so the judge does not share weights/family with the generator):
     ```bash
     ollama pull qwen2.5:3b
     ollama pull llama3.2:3b
     ```
- **Option B (Free Hosted OpenAI-Compatible Endpoint)**:
  Copy [.env.example](.env.example) to `.env` and configure `OPENAI_BASE_URL` + `OPENAI_API_KEY` (or `GROQ_API_KEY` / `GEMINI_API_KEY` / `HF_TOKEN`).

### Setup
```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

---

## CLI Usage

```bash
# 1. Build, test, calibrate, and optimize an agent unattended
python -m forgeai.cli run \
  --brief "I need an assistant that answers HR policy questions for shore staff..." \
  --docs samples/hr_policy/docs \
  --out runs/hr_policy \
  --non-interactive

# Optional: interactive intake + human approval checkpoint (--approve) + 3-prompt tournament (--tournament)
python -m forgeai.cli run --brief "..." --docs ./docs --out runs/custom --approve --tournament

# 2. Chat with any generated agent (returns {answer, sources, refused, confidence})
python -m forgeai.cli chat --agent runs/hr_policy/agent.yaml
python -m forgeai.cli chat --agent runs/hr_policy/agent.yaml --query "How many annual leave days do shore staff get?"

# 3. Evaluate an agent against an evalset
python -m forgeai.cli eval --agent runs/hr_policy/agent.yaml --evalset runs/hr_policy/evalset.json --split holdout

# 4. Regression mode when documents change
python -m forgeai.cli regress --agent runs/hr_policy/agent.yaml --docs ./updated_docs --evalset runs/hr_policy/evalset.json --out runs/hr_policy/regression.md

# 5. Launch Streamlit UI (Factory + Chat Runner + Run Reports)
streamlit run app.py
```

---

## How the Judge Is Defended

1. **Deterministic Checks First** ([`forgeai/judge.py`](forgeai/judge.py)): Refusal detection, cited source matching, fuzzy key-fact matching, and numeric grounding (significant numbers in the answer must exist in retrieved context or tool outputs) run before any LLM judge is invoked. If all deterministic checks pass, the LLM judge is never called.
2. **Self-Preference Defense**: [`forgeai/llm.py`](forgeai/llm.py) automatically selects a judge model from a **different model family** (`llama3.2:3b` vs `qwen2.5:3b`) and logs a warning if only one family is available.
3. **Position & Verbosity Bias Defense**: Uses a pointwise binary rubric ([`prompts/judge_pointwise_v1.txt`](prompts/judge_pointwise_v1.txt)) instructing the judge to ignore response length and evaluate only factual grounding and rubric items.
4. **Judge Calibration**: Every run grades 24 planted known-good and known-bad answers across 6 failure types (`calibration.json`) and reports TP/TN/FP/FN accuracy.
5. **Contradiction Re-ask**: If the LLM judge verdict contradicts its own rationale, it is re-asked once with a `SELF-CONSISTENCY ALERT`.

---

## Requirements Traceability Table

| Requirement | Implementation | Tests | Evidence Artifact |
| --- | --- | --- | --- |
| **1. Intake Interviewer** (`--non-interactive` + interactive) | [`forgeai/intake.py`](forgeai/intake.py), [`prompts/intake_questions_v1.txt`](prompts/intake_questions_v1.txt) | [`tests/test_e2e_smoke.py`](tests/test_e2e_smoke.py) | [`runs/hr_policy/requirements.json`](runs/hr_policy/requirements.json) |
| **2. Groundability Guard** | [`forgeai/groundability.py`](forgeai/groundability.py), [`prompts/groundability_topics_v1.txt`](prompts/groundability_topics_v1.txt) | [`tests/test_groundability.py`](tests/test_groundability.py) | [`runs/hr_policy/groundability.json`](runs/hr_policy/groundability.json) |
| **3. Declarative Agent & Justified Tools** | [`forgeai/generator.py`](forgeai/generator.py), [`forgeai/tools/registry.py`](forgeai/tools/registry.py) | [`tests/test_schemas.py`](tests/test_schemas.py), [`tests/test_tools.py`](tests/test_tools.py) | [`runs/hr_policy/agent.yaml`](runs/hr_policy/agent.yaml), [`runs/ship_spares/agent.yaml`](runs/ship_spares/agent.yaml) |
| **4. Eval Generator & Verbatim Verifier** | [`forgeai/evalgen.py`](forgeai/evalgen.py), [`prompts/evalgen_cases_v1.txt`](prompts/evalgen_cases_v1.txt) | [`tests/test_evalgen.py`](tests/test_evalgen.py) | [`runs/hr_policy/evalset.json`](runs/hr_policy/evalset.json) |
| **5. Bias-Defended Calibrated Judge** | [`forgeai/judge.py`](forgeai/judge.py), [`prompts/judge_pointwise_v1.txt`](prompts/judge_pointwise_v1.txt) | [`tests/test_judge.py`](tests/test_judge.py) | [`runs/hr_policy/calibration.json`](runs/hr_policy/calibration.json) |
| **6. Critic-Optimizer Loop + Rollback** | [`forgeai/optimizer.py`](forgeai/optimizer.py) | [`tests/test_optimizer.py`](tests/test_optimizer.py) | [`runs/hr_policy/iterations.json`](runs/hr_policy/iterations.json) |
| **7. Honest Reporting** | [`forgeai/report.py`](forgeai/report.py) | [`tests/test_e2e_smoke.py`](tests/test_e2e_smoke.py) | [`runs/hr_policy/report.md`](runs/hr_policy/report.md), [`runs/ship_spares/report.md`](runs/ship_spares/report.md) |
| **8. Generic Chat Runner & UI** | [`forgeai/runner.py`](forgeai/runner.py), [`forgeai/cli.py`](forgeai/cli.py), [`app.py`](app.py) | [`tests/test_e2e_smoke.py`](tests/test_e2e_smoke.py) | CLI `chat` + Streamlit `app.py` |
| **9. Two Full Demos + 2 Unseen Checks** | [`samples/generate_samples.py`](samples/generate_samples.py) | [`tests/test_ingestion_retrieval.py`](tests/test_ingestion_retrieval.py) | [`runs/hr_policy/`](runs/hr_policy/), [`runs/ship_spares/`](runs/ship_spares/), [`runs/unseen_check/`](runs/unseen_check/), [`runs/single_pdf_check/`](runs/single_pdf_check/) |

---

## Known Limitations & Future Work

- **Synthetic corpora**: All sample corpora were generated by the same system. Real-world document sets with inconsistent formatting, scanned PDFs, or domain-specific jargon will likely require tuning of chunking and groundability thresholds.
- **Small holdout sets**: 8-10 holdout cases per run means 100% holdout scores carry wide confidence intervals. One wrong answer = -10 to -12 percentage points.
- **Lexical retrieval only**: Hybrid BM25 + TF-IDF is lexical/statistical; dense paraphrases (e.g. "daily rate" vs "rental fee") can still cause false groundability gaps or retrieval misses without embeddings.
- **Small-model instability**: 3B models occasionally mis-associate adjacent figures or refuse answerable questions. The deterministic refusal gate catches many cases but not all.
- **Optimizer convergence**: On two of four runs the optimizer reverted all 3 patches (no improvement found within the patch budget). The root cause is a persistent prompt-defect failure type the current patch templates do not address.
- **Future Work**: Dense embeddings (`nomic-embed-text` via Ollama), multi-hop query decomposition, hosted Streamlit Community Cloud deployment.

---

## Documentation & License
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Engineering Decisions](docs/DECISIONS.md)
- [5-Minute Demo Script](docs/DEMO_SCRIPT.md)
- [MIT License](LICENSE)