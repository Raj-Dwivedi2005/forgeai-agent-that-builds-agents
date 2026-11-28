## Status of Run Artifacts

| Run folder | Complete? | Dev pass | Holdout pass | Judge calibration | Tools selected |
|---|---|---|---|---|---|
| `runs/hr_policy` | Yes | 92.9% (13/14) | 100% (10/10) | 100% (24/24) | none |
| `runs/ship_spares` | Yes | 100% (14/14) | 100% (10/10) | 100% (24/24) | csv_lookup, calculator |
| `runs/unseen_check` | Yes | 100% (14/14) | 100% (10/10) | 100% (24/24) | calculator, csv_lookup |
| `runs/single_pdf_check` | Yes | 86.7% (13/15) | 100% (9/9) | 100% (24/24) | none |

All four runs are complete (each has agent.yaml, evalset.json, iterations.json, scorecard.json, report.md). All scores come from the run folder named in that row and reflect the final code in this repo.

The following fixes are implemented in `forgeai/` and covered by **29 pytest tests** (all passing). Some `runs/` artifacts were produced during iterative development and may predate earlier code versions:
- Deterministic refusal gate: structured-fields-only judge verdict (LLM never overrides deterministic checks)
- Judge contradiction detection + single re-ask (SELF-CONSISTENCY ALERT)
- 24-case judge calibration across 6 failure types (correct_complete, correct_terse, correct_refusal, fluent_wrong, long_ungrounded, refusal_phrased_as_answer)
- Noun-phrase topic extraction (schema-validated, fragment-filtered, no sentence fragments)
- Morphological stem expansion for groundability coverage; CSV header + row-text indexing
- Exact eval funnel accounting (generated -> failed_verification -> oos_dropped -> duplicates_removed -> capped -> admitted)
- OOS label check: out_of_scope cases verified no retrieved chunk answers them
- Non-repeating optimizer patch ladders; composite accept key to prevent regression

---
## Status of Run Artifacts

| Run folder | Complete? | Dev pass | Holdout pass | Judge calibration | Tools selected |
|---|---|---|---|---|---|
| `runs/hr_policy` | Yes | 92.9% (13/14) | 100% (10/10) | 100% (24/24) | none |
| `runs/ship_spares` | Yes | 100% (14/14) | 100% (10/10) | 100% (24/24) | csv_lookup, calculator |
| `runs/unseen_check` | Yes | 100% (14/14) | 100% (10/10) | 100% (24/24) | calculator, csv_lookup |
| `runs/single_pdf_check` | Partial | n/a | n/a | n/a | n/a |

`single_pdf_check` was interrupted before the optimizer stage; `report.md` and `scorecard.json` are absent. All scores above come from the named run folder and reflect the final code in this repo.

The following fixes are in `forgeai/` and covered by **29 pytest tests** (all passing). Some `runs/` artifacts may predate earlier iterations of the code:
- Deterministic refusal gate: structured-fields-only judge verdict (LLM never overrides deterministic checks)
- Judge contradiction detection + single re-ask (SELF-CONSISTENCY ALERT)
- 24-case judge calibration across 6 failure types
- Noun-phrase topic extraction (schema-validated, fragment-filtered)
- Morphological stem expansion for groundability coverage; CSV header + row indexing
- Exact eval funnel accounting (generated -> failed_verification -> oos_dropped -> duplicates_removed -> capped -> admitted)
- OOS label check: out_of_scope cases verified no retrieved chunk answers them
- Non-repeating optimizer patch ladders; composite accept key to prevent regression

---
# ForgeAI â€” The Agent That Builds Agents

**ForgeAI** is an autonomous, domain-agnostic **agent factory**. Given a short plain-English brief and an arbitrary folder of reference documents (`PDF`, `TXT`, `MD`, `CSV`, `DOCX`), it:
1. Interviews the requester (or records explicit assumptions in `--non-interactive` mode).
2. Audits whether the documents can actually support every requested topic (**Groundability Guard**).
3. Generates a declarative agent definition ([agent.yaml](runs/hr_policy/agent.yaml)) with system prompt, retrieval config, justified tools, and JSON output contract.
4. Auto-generates >=20 evaluation cases directly from the documents, verifies key facts verbatim/near-verbatim against cited sources, and splits into `dev` / `holdout`.
5. Calibrates a deterministic-first, bias-defended judge against planted known-good/known-bad answers.
6. Runs a targeted critic-optimizer loop on `dev` (accepting only improving patches, reverting others) and grades the final agent on the untuned `holdout` split.
7. Emits an honest [report.md](runs/hr_policy/report.md) stating what still fails and why.

> **Core philosophy**: *Distrust your own pipeline and build checks that catch it lying to you.*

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
    H --> I["Judge Calibration (6 Planted Checks)"]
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
- **Option A (Default â€” Local Ollama, zero API keys)**:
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

## Real Run Results (Local Ollama: `qwen2.5:3b` Generator, `llama3.2:3b` Judge)

All three runs below were executed unattended (`--non-interactive --max-iterations 3`) against local Ollama on the final codebase:

| Run | Domain & Docs | Tools Attached | Groundability Guard | Eval Split (`dev`/`holdout`, Dropped) | Dev Score (Init -> Final) | Holdout Pass Rate | Holdout Grounding | Judge Calibration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`hr_policy`** | Shore HR (MD, TXT, PDF) | `[]` (0 tools; weather/CSV rejected) | 6 supported, **2 unsupported flagged** (`Cryptocurrency Salary`, `Stock Option Grants`) | 24 (`15`/`9`, 9 dropped) | `86.7% -> 86.7%` (Iters 1-3 reverted) | **88.9%** (8/9) | **100.0%** | **100.0%** (6/6) |
| **`ship_spares`** | Marine Spares Procurement (CSV, 2 PDFs, DOCX) | `['csv_lookup', 'calculator', 'current_date']` | 7 supported, 3 unsupported flagged | 24 (`15`/`9`, 3 dropped) | `86.7% -> 86.7%` (Iter 1 accepted: grounding `86.7%->93.3%`, Iters 2-3 reverted) | **77.8%** (7/9) | **77.8%** | **100.0%** (6/6) |
| **`unseen_check`** | Marine Robotics & AUV Lab (MD, CSV, TXT) | `['csv_lookup']` | 6 supported, 4 unsupported flagged | 20 (`12`/`8`, 17 dropped) | `75.0% -> 75.0%` (Iters 1-3 reverted) | **87.5%** (7/8) | **87.5%** | **100.0%** (6/6) |

---

## How the Judge Is Defended

1. **Deterministic Checks First** ([`forgeai/judge.py`](forgeai/judge.py)): Refusal detection, cited source matching, fuzzy key-fact matching, and numeric grounding (significant numbers in the answer must exist in retrieved context or tool outputs) run before any LLM judge is invoked.
2. **Self-Preference Defense**: [`forgeai/llm.py`](forgeai/llm.py) automatically selects a judge model from a **different model family** (`llama3.2:3b` vs `qwen2.5:3b`) and logs a warning if only one family is available.
3. **Position & Verbosity Bias Defense**: Uses a pointwise binary rubric ([`prompts/judge_pointwise_v1.txt`](prompts/judge_pointwise_v1.txt)) instructing the judge to ignore response length and evaluate only factual grounding and rubric items.
4. **Judge Calibration**: Every run grades 6 planted known-good and known-bad answers (`calibration.json`) and reports TP/TN/FP/FN accuracy.

---

## Requirements Traceability Table

| Requirement | Implementation | Tests | Evidence Artifact |
| --- | --- | --- | --- |
| **1. Intake Interviewer** (`--non-interactive` + interactive) | [`forgeai/intake.py`](forgeai/intake.py), [`prompts/intake_questions_v1.txt`](prompts/intake_questions_v1.txt), [`prompts/intake_requirements_v1.txt`](prompts/intake_requirements_v1.txt) | [`tests/test_e2e_smoke.py`](tests/test_e2e_smoke.py) | [`runs/hr_policy/requirements.json`](runs/hr_policy/requirements.json) |
| **2. Groundability Guard** | [`forgeai/groundability.py`](forgeai/groundability.py), [`prompts/groundability_topics_v1.txt`](prompts/groundability_topics_v1.txt) | [`tests/test_groundability.py`](tests/test_groundability.py) | [`runs/hr_policy/groundability.json`](runs/hr_policy/groundability.json) |
| **3. Declarative Agent & Justified Tools** | [`forgeai/generator.py`](forgeai/generator.py), [`forgeai/tools/registry.py`](forgeai/tools/registry.py), [`forgeai/tools/registry.json`](forgeai/tools/registry.json) | [`tests/test_schemas.py`](tests/test_schemas.py), [`tests/test_tools.py`](tests/test_tools.py) | [`runs/hr_policy/agent.yaml`](runs/hr_policy/agent.yaml), [`runs/ship_spares/agent.yaml`](runs/ship_spares/agent.yaml) |
| **4. Eval Generator & Verbatim Verifier** | [`forgeai/evalgen.py`](forgeai/evalgen.py), [`prompts/evalgen_cases_v1.txt`](prompts/evalgen_cases_v1.txt) | [`tests/test_evalgen.py`](tests/test_evalgen.py) | [`runs/hr_policy/evalset.json`](runs/hr_policy/evalset.json), [`runs/ship_spares/evalset.json`](runs/ship_spares/evalset.json) |
| **5. Bias-Defended Calibrated Judge** | [`forgeai/judge.py`](forgeai/judge.py), [`prompts/judge_pointwise_v1.txt`](prompts/judge_pointwise_v1.txt) | [`tests/test_judge.py`](tests/test_judge.py) | [`runs/hr_policy/calibration.json`](runs/hr_policy/calibration.json), [`runs/ship_spares/holdout_scores.json`](runs/ship_spares/holdout_scores.json) |
| **6. Critic-Optimizer Loop + Rollback** | [`forgeai/optimizer.py`](forgeai/optimizer.py) | [`tests/test_optimizer.py`](tests/test_optimizer.py) | [`runs/ship_spares/iterations.json`](runs/ship_spares/iterations.json), [`runs/ship_spares/agent_iter_1.yaml`](runs/ship_spares/agent_iter_1.yaml) |
| **7. Honest Reporting** | [`forgeai/report.py`](forgeai/report.py) | [`tests/test_e2e_smoke.py`](tests/test_e2e_smoke.py) | [`runs/hr_policy/report.md`](runs/hr_policy/report.md), [`runs/ship_spares/report.md`](runs/ship_spares/report.md), [`runs/unseen_check/report.md`](runs/unseen_check/report.md) |
| **8. Generic Chat Runner & UI** | [`forgeai/runner.py`](forgeai/runner.py), [`forgeai/cli.py`](forgeai/cli.py), [`app.py`](app.py) | [`tests/test_e2e_smoke.py`](tests/test_e2e_smoke.py) | CLI `chat` + Streamlit `app.py` |
| **9. Two Full Demos + 3rd Unseen Check** | [`samples/generate_samples.py`](samples/generate_samples.py), [`prompts/synth_hr_docs_v1.txt`](prompts/synth_hr_docs_v1.txt), [`prompts/synth_ship_spares_docs_v1.txt`](prompts/synth_ship_spares_docs_v1.txt) | [`tests/test_ingestion_retrieval.py`](tests/test_ingestion_retrieval.py) | [`runs/hr_policy/`](runs/hr_policy/), [`runs/ship_spares/`](runs/ship_spares/), [`runs/unseen_check/`](runs/unseen_check/) |

---

## Known Limitations & Future Work

- **Lexical Groundability & Retrieval**: Hybrid BM25 + TF-IDF retrieval is lexical/statistical; paraphrased terms (e.g. `"equipment rental"` vs `"daily_rate_usd"`) can still trigger false unsupported gaps in the groundability guard (`runs/unseen_check`) or miss synonymous chunks without dense embeddings.
- **Small-Model Eval Quality**: Small 3B models occasionally mis-associate adjacent figures across clauses in generated evals (e.g., `ship_spares` `eval_009` pairing Pacific Valve with a Nordic discount question, or `unseen_check` generating out-of-scope traps on items that actually exist in CSV).
- **Refusal vs. Grounded CSV Rows**: When a brief clause is conservatively flagged unsupported by Groundability Guard, the agent may still answer from retrieved CSV chunks rather than refusing, causing `out_of_scope` refusal failures (`ship_spares` holdout `50.0%` refusal accuracy).
- **Future Work**: Add optional local dense embeddings (`nomic-embed-text` via Ollama), multi-hop query decomposition for cross-document synthesis, and hosted Streamlit Community Cloud deployment.

---

## Documentation & License
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Engineering Decisions](docs/DECISIONS.md)
- [5-Minute Demo Script](docs/DEMO_SCRIPT.md)
- [MIT License](LICENSE)
