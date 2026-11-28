# ForgeAI Run Report: `forgeai-marine-robotics-and-auv-lab`

## 1. Executive Summary & Honest Scorecard
- **Brief**: I need a Marine Robotics and AUV Lab assistant for university researchers that answers lab safety rules for LiPo charging and pressure tank testing, looks up equipment daily rental rates and deposits in the inventory CSV, calculates multi-day booking totals, and explains booking cutoff and cancellation rules.
- **LLM Provider**: `ollama` | **Generator**: `qwen2.5:3b` | **Judge**: `llama3.2:3b`
- **Dev Pass Rate**: 100.0% (initial) -> **100.0%** (final, 14/14; note: with `dev=14`, 1 case is ~7.1 percentage points)
- **Holdout Pass Rate (Untuned)**: **100.0%** (10/10)
- **Holdout Grounding Rate**: 100.0% | **Holdout Refusal Accuracy**: 100.0%
- **Judge Calibration Accuracy**: **100.0%** (24/24 planted cases; FP=0, FN=0)

## 2. Document Ingestion & Groundability Guard
- Loaded **3/3** files (5 chunks).
  - `booking_sop.txt` (txt): **ok**, 1 chunks
  - `equipment_inventory.csv` (csv): **ok**, 2 chunks
  - `lab_safety_manual.md` (md): **ok**, 2 chunks

- **Groundability Threshold**: 0.18
- **Supported Topics (6)**: LiPo Battery Charging, Pressure Tank Testing, Equipment Rental Rates, Inventory Deposits, Multi-Day Bookings, Cancellation Policies
- **Unsupported Gaps Flagged & Added to Must-Refuse (1)**: Booking Cutoff Rules
  - **LiPo Battery Charging**: SUPPORTED (score=0.94; Supported deterministically (coverage=0.94, overlap=1.00, tfidf=0.24).)
  - **Pressure Tank Testing**: SUPPORTED (score=0.83; Supported deterministically (coverage=0.83, overlap=1.00, tfidf=0.12).)
  - **Equipment Rental Rates**: SUPPORTED (score=0.70; Supported deterministically (coverage=0.70, overlap=0.80, tfidf=0.16).)
  - **Inventory Deposits**: SUPPORTED (score=0.72; Supported deterministically (coverage=0.72, overlap=1.00, tfidf=0.00).)
  - **Multi-Day Bookings**: SUPPORTED (score=0.56; Supported (quote-verified: "Equipment bookings must be submitted at least 48 hours before the scheduled pick"; coverage=0.56, overlap=0.60).)
  - **Booking Cutoff Rules**: UNSUPPORTED -> MUST REFUSE (score=0.38; Unsupported gap (The provided excerpts do not cover any specific booking cutoff rules or procedures. coverage=0.38, overlap=0.40).)
  - **Cancellation Policies**: SUPPORTED (score=0.84; Supported deterministically (coverage=0.84, overlap=1.00, tfidf=0.08).)

## 3. Produced Agent Configuration & Refusal Gate
- **Retrieval**: `chunk_size=600`, `chunk_overlap=100`, `top_k=4`, `hybrid_weight=0.55`, `refusal_gate_min_score=0.08`
- **Attached Tools (2)**:
  - `calculator`: Calculates multi-day booking totals for cost and pricing computations. *(rule: keyword:calculates)*
  - `csv_lookup`: Required by brief (csv_present + keyword:csv): Search and filter structured rows in CSV files inside the agent's document folder (parts c *(rule: csv_present + keyword:csv)*

### Deterministic Refusal Gate (Before vs. After)
| Split | Gated Cases | Refusal Acc (Before Gate) | Refusal Acc (After Gate) |
| --- | --- | --- | --- |
| `dev` (initial) | 1 | 0.0% | 100.0% |
| `holdout` (final) | 1 | 100.0% | 100.0% |

## 4. Evaluation Set Verification & Funnel Accounting
Generated over **3** LLM round(s) with exact additive accounting (`total_generated = failed_verification + oos_dropped + duplicates + capped + admitted`):

| Stage | Count |
| --- | --- |
| Total candidates generated | 41 |
| Failed key-fact/source verification | 6 |
| `out_of_scope` dropped (answered by docs) | 2 |
| Duplicates removed | 8 |
| Capped after quota (`max_admitted`) | 1 |
| **Admitted verified cases** | **24** (`dev=14`, `holdout=10`) |

## 5. Critic-Optimizer Iteration Log
- **Acceptance rule**: Accept a non-repeating patch if primary `dev` pass rate strictly improves, **or** if `dev` pass rate ties and secondary metrics (`grounding_rate`, mean `key_fact_coverage`) strictly improve; otherwise revert.
- No optimization patches required or executed.

## 6. What Still Fails & Why (Honest Failure Analysis)
- All dev and holdout cases passed on this run.

## 7. Judge Calibration (Per-Type Breakdown) & System Limits
- **Overall Calibration**: **100.0%** (24/24; TP=12, TN=12, FP=0, FN=0).

| Calibration Type | Correct | Total | Accuracy |
| --- | --- | --- | --- |
| `correct_complete` | 4 | 4 | 100.0% |
| `correct_terse` | 4 | 4 | 100.0% |
| `correct_refusal` | 4 | 4 | 100.0% |
| `fluent_wrong` | 4 | 4 | 100.0% |
| `long_ungrounded` | 4 | 4 | 100.0% |
| `refusal_phrased_as_answer` | 4 | 4 | 100.0% |

- **Telemetry**: calls=63, cache_hits=24, json_repairs=0, deterministic_fallbacks=0, tokens=66755, elapsed=459.57s.
- **Known Limits**: Hybrid BM25+TF-IDF retrieval is lexical/statistical and can miss deep synonyms; small open models occasionally require JSON repair or deterministic fallback; auto-generated evals reflect facts extractable from source chunks rather than external human-authored edge cases.
