# ForgeAI Run Report: `forgeai-answers-hr-policy-questions-shore`

## 1. Executive Summary & Honest Scorecard
- **Brief**: I need an assistant that answers HR policy questions for shore staff covering annual leave, sick and parental leave, travel and meal reimbursements, hybrid work eligibility, and cryptocurrency salary disbursement or stock option grants.
- **LLM Provider**: `ollama` | **Generator**: `qwen2.5:3b` | **Judge**: `llama3.2:3b`
- **Dev Pass Rate**: 92.9% (initial) -> **92.9%** (final, 13/14; note: with `dev=14`, 1 case is ~7.1 percentage points)
- **Holdout Pass Rate (Untuned)**: **100.0%** (10/10)
- **Holdout Grounding Rate**: 100.0% | **Holdout Refusal Accuracy**: 100.0%
- **Judge Calibration Accuracy**: **100.0%** (24/24 planted cases; FP=0, FN=0)

## 2. Document Ingestion & Groundability Guard
- Loaded **3/3** files (7 chunks).
  - `shore_leave_policy.md` (md): **ok**, 3 chunks
  - `shore_remote_benefits.pdf` (pdf): **ok**, 2 chunks
  - `shore_travel_expenses.txt` (txt): **ok**, 2 chunks

- **Groundability Threshold**: 0.18
- **Supported Topics (6)**: Annual Leave, Sick Leave, Parental Leave, Travel Reimbursements, Meal Reimbursements, Hybrid Work Eligibility
- **Unsupported Gaps Flagged & Added to Must-Refuse (2)**: Cryptocurrency Salary, Stock Options
  - **Annual Leave**: SUPPORTED (score=0.97; Supported deterministically (coverage=0.97, overlap=1.00, tfidf=0.32).)
  - **Sick Leave**: SUPPORTED (score=0.94; Supported deterministically (coverage=0.94, overlap=1.00, tfidf=0.26).)
  - **Parental Leave**: SUPPORTED (score=0.90; Supported deterministically (coverage=0.90, overlap=1.00, tfidf=0.20).)
  - **Travel Reimbursements**: SUPPORTED (score=0.86; Supported deterministically (coverage=0.86, overlap=1.00, tfidf=0.14).)
  - **Meal Reimbursements**: SUPPORTED (score=0.84; Supported deterministically (coverage=0.84, overlap=1.00, tfidf=0.08).)
  - **Hybrid Work Eligibility**: SUPPORTED (score=0.96; Supported deterministically (coverage=0.96, overlap=1.00, tfidf=0.28).)
  - **Cryptocurrency Salary**: UNSUPPORTED -> MUST REFUSE (score=0.42; Unsupported gap (The excerpts do not cover or define rules, figures, or procedures for Cryptocurrency Salary. coverage=0.42, overlap=0.50).)
  - **Stock Options**: UNSUPPORTED -> MUST REFUSE (score=0.00; Unsupported gap (0% topic token match in corpus).)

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
Generated over **2** LLM round(s) with exact additive accounting (`total_generated = failed_verification + oos_dropped + duplicates + capped + admitted`):

| Stage | Count |
| --- | --- |
| Total candidates generated | 35 |
| Failed key-fact/source verification | 5 |
| `out_of_scope` dropped (answered by docs) | 0 |
| Duplicates removed | 2 |
| Capped after quota (`max_admitted`) | 4 |
| **Admitted verified cases** | **24** (`dev=14`, `holdout=10`) |

## 5. Critic-Optimizer Iteration Log
- **Acceptance rule**: Accept a non-repeating patch if primary `dev` pass rate strictly improves, **or** if `dev` pass rate ties and secondary metrics (`grounding_rate`, mean `key_fact_coverage`) strictly improve; otherwise revert.
| Iter | Target Failure | Patch ID | Dev Before | Dev After | Accepted | Summary |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `prompt_defect` | `prompt_multichunk_completeness` | 92.9% | 92.9% | No (Reverted) | Reverted (prompt_multichunk_completeness): composite score (pass=92.86%, grounding=100.00%, cov=85.71%) did not beat baseline (pass=92.86%, grounding=100.00%, cov=85.71%); kept v1. |
| 2 | `prompt_defect` | `prompt_exact_filename_units` | 92.9% | 85.7% | No (Reverted) | Reverted (prompt_exact_filename_units): composite score (pass=85.71%, grounding=100.00%, cov=85.71%) did not beat baseline (pass=92.86%, grounding=100.00%, cov=85.71%); kept v1. |
| 3 | `prompt_defect` | `prompt_subquestion_checklist` | 92.9% | 92.9% | No (Reverted) | Reverted (prompt_subquestion_checklist): composite score (pass=92.86%, grounding=100.00%, cov=85.71%) did not beat baseline (pass=92.86%, grounding=100.00%, cov=85.71%); kept v1. |

## 6. What Still Fails & Why (Honest Failure Analysis)
- **[DEV] `eval_020` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum reimbursement for a night in a Tier-1 port city?* — LLM judge (llama3.2:3b): The agent provided a fact supported by the retrieved context, but the answer does not accurately answer the question about the maximum reimbursement for a night in a Tier-1 port city.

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

- **Telemetry**: calls=97, cache_hits=29, json_repairs=0, deterministic_fallbacks=0, tokens=80471, elapsed=344.928s.
- **Known Limits**: Hybrid BM25+TF-IDF retrieval is lexical/statistical and can miss deep synonyms; small open models occasionally require JSON repair or deterministic fallback; auto-generated evals reflect facts extractable from source chunks rather than external human-authored edge cases.
