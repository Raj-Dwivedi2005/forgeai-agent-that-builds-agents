# ForgeAI Run Report: `forgeai-public-library-circulation-desk-patrons`

## 1. Executive Summary & Honest Scorecard
- **Brief**: I need a public library circulation desk assistant for patrons that answers rules on book borrowing limits, late overdue fines, room reservation hours, and digital e-book holds.
- **LLM Provider**: `ollama` | **Generator**: `qwen2.5:3b` | **Judge**: `llama3.2:3b`
- **Dev Pass Rate**: 86.7% (initial) -> **86.7%** (final, 13/15; note: with `dev=15`, 1 case is ~6.7 percentage points)
- **Holdout Pass Rate (Untuned)**: **100.0%** (9/9)
- **Holdout Grounding Rate**: 100.0% | **Holdout Refusal Accuracy**: 100.0%
- **Judge Calibration Accuracy**: **100.0%** (24/24 planted cases; FP=0, FN=0)

## 2. Document Ingestion & Groundability Guard
- Loaded **1/1** files (3 chunks).
  - `library_circulation_policy.pdf` (pdf): **ok**, 3 chunks

- **Groundability Threshold**: 0.18
- **Supported Topics (4)**: Book Borrowing Limits, Late Fines, Room Hours, E-Book Holds
- **Unsupported Gaps Flagged & Added to Must-Refuse (0)**: (none)
  - **Book Borrowing Limits**: SUPPORTED (score=0.87; Supported deterministically (coverage=0.87, overlap=1.00, tfidf=0.20).)
  - **Late Fines**: SUPPORTED (score=0.73; Supported deterministically (coverage=0.73, overlap=1.00, tfidf=0.10).)
  - **Room Hours**: SUPPORTED (score=0.78; Supported deterministically (coverage=0.78, overlap=1.00, tfidf=0.06).)
  - **E-Book Holds**: SUPPORTED (score=0.77; Supported deterministically (coverage=0.77, overlap=1.00, tfidf=0.15).)

## 3. Produced Agent Configuration & Refusal Gate
- **Retrieval**: `chunk_size=600`, `chunk_overlap=100`, `top_k=4`, `hybrid_weight=0.55`, `refusal_gate_min_score=0.08`
- **Attached Tools (0)**:
  - *(None attached — pure document-grounded agent)*

### Deterministic Refusal Gate (Before vs. After)
| Split | Gated Cases | Refusal Acc (Before Gate) | Refusal Acc (After Gate) |
| --- | --- | --- | --- |
| `dev` (initial) | 1 | 100.0% | 100.0% |
| `holdout` (final) | 1 | 100.0% | 100.0% |

## 4. Evaluation Set Verification & Funnel Accounting
Generated over **3** LLM round(s) with exact additive accounting (`total_generated = failed_verification + oos_dropped + duplicates + capped + admitted`):

| Stage | Count |
| --- | --- |
| Total candidates generated | 36 |
| Failed key-fact/source verification | 3 |
| `out_of_scope` dropped (answered by docs) | 0 |
| Duplicates removed | 2 |
| Capped after quota (`max_admitted`) | 7 |
| **Admitted verified cases** | **24** (`dev=15`, `holdout=9`) |

## 5. Critic-Optimizer Iteration Log
- **Acceptance rule**: Accept a non-repeating patch if primary `dev` pass rate strictly improves, **or** if `dev` pass rate ties and secondary metrics (`grounding_rate`, mean `key_fact_coverage`) strictly improve; otherwise revert.
| Iter | Target Failure | Patch ID | Dev Before | Dev After | Accepted | Summary |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `prompt_defect` | `prompt_multichunk_completeness` | 86.7% | 86.7% | No (Reverted) | Reverted (prompt_multichunk_completeness): composite score (pass=86.67%, grounding=100.00%, cov=80.00%) did not beat baseline (pass=86.67%, grounding=100.00%, cov=80.00%); kept v1. |
| 2 | `prompt_defect` | `prompt_exact_filename_units` | 86.7% | 86.7% | No (Reverted) | Reverted (prompt_exact_filename_units): composite score (pass=86.67%, grounding=100.00%, cov=73.33%) did not beat baseline (pass=86.67%, grounding=100.00%, cov=80.00%); kept v1. |
| 3 | `prompt_defect` | `prompt_subquestion_checklist` | 86.7% | 86.7% | No (Reverted) | Reverted (prompt_subquestion_checklist): composite score (pass=86.67%, grounding=100.00%, cov=80.00%) did not beat baseline (pass=86.67%, grounding=100.00%, cov=80.00%); kept v1. |

## 6. What Still Fails & Why (Honest Failure Analysis)
- **[DEV] `eval_005` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum amount of overdue fines before borrowing privileges are suspended?* — LLM judge (llama3.2:3b): The answer does not mention USD 25.00, which is the correct threshold for suspending borrowing privileges.
- **[DEV] `eval_013` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum fine for a lost book?* — LLM judge (llama3.2:3b): The answer does not mention the USD 15 processing fee for lost items, which is a key fact supported by the retrieved context.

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

- **Telemetry**: calls=104, cache_hits=24, json_repairs=1, deterministic_fallbacks=0, tokens=83948, elapsed=530.186s.
- **Known Limits**: Hybrid BM25+TF-IDF retrieval is lexical/statistical and can miss deep synonyms; small open models occasionally require JSON repair or deterministic fallback; auto-generated evals reflect facts extractable from source chunks rather than external human-authored edge cases.
