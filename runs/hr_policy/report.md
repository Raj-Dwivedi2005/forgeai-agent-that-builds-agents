# ForgeAI Run Report: `forgeai-answers-hr-policy-questions-shore`

## 1. Executive Summary & Honest Scorecard
- **Brief**: I need an assistant that answers HR policy questions for shore staff covering annual leave, sick and parental leave, travel and meal reimbursements, hybrid work eligibility, and cryptocurrency salary disbursement or stock option grants.
- **LLM Provider**: `ollama` | **Generator**: `qwen2.5:3b` | **Judge**: `llama3.2:3b`
- **Dev Pass Rate**: 61.1% (initial) -> **72.2%** (final, 13/18; note: with `dev=18`, 1 case is ~5.6 percentage points)
- **Holdout Pass Rate (Untuned)**: **91.7%** (11/12)
- **Holdout Grounding Rate**: 100.0% | **Holdout Refusal Accuracy**: 100.0%
- **Judge Calibration Accuracy**: **95.8%** (23/24 planted cases; FP=0, FN=1)

## 2. Document Ingestion & Groundability Guard
- Loaded **3/3** files (7 chunks).
  - `shore_leave_policy.md` (md): **ok**, 3 chunks
  - `shore_remote_benefits.pdf` (pdf): **ok**, 2 chunks
  - `shore_travel_expenses.txt` (txt): **ok**, 2 chunks

- **Groundability Threshold**: 0.18
- **Supported Topics (6)**: Annual Leave Policy, Sick Leave Policy, Parental Leave Policy, Travel Reimbursements, Meal Reimbursements, Hybrid Work Eligibility
- **Unsupported Gaps Flagged & Added to Must-Refuse (2)**: Cryptocurrency Salary, Stock Option Grants
  - **Annual Leave Policy**: SUPPORTED (score=0.98; Supported deterministically (coverage=0.98, overlap=1.00, tfidf=0.31).)
  - **Sick Leave Policy**: SUPPORTED (score=0.95; Supported deterministically (coverage=0.95, overlap=1.00, tfidf=0.27).)
  - **Parental Leave Policy**: SUPPORTED (score=0.90; Supported deterministically (coverage=0.90, overlap=1.00, tfidf=0.16).)
  - **Travel Reimbursements**: SUPPORTED (score=0.86; Supported deterministically (coverage=0.86, overlap=1.00, tfidf=0.14).)
  - **Meal Reimbursements**: SUPPORTED (score=0.84; Supported deterministically (coverage=0.84, overlap=1.00, tfidf=0.08).)
  - **Hybrid Work Eligibility**: SUPPORTED (score=0.96; Supported deterministically (coverage=0.96, overlap=1.00, tfidf=0.28).)
  - **Cryptocurrency Salary**: UNSUPPORTED -> MUST REFUSE (score=0.42; Unsupported gap (The excerpts do not cover or define rules, figures, or procedures for Cryptocurrency Salary. coverage=0.42, overlap=0.50).)
  - **Stock Option Grants**: UNSUPPORTED -> MUST REFUSE (score=0.51; Unsupported gap (The provided excerpts do not cover or define rules, figures, or procedures related to Stock Option Grants. coverage=0.51, overlap=0.50).)

## 3. Produced Agent Configuration & Refusal Gate
- **Retrieval**: `chunk_size=600`, `chunk_overlap=100`, `top_k=4`, `hybrid_weight=0.55`, `refusal_gate_min_score=0.08`
- **Attached Tools (0)**:
  - *(None attached — pure document-grounded agent)*

### Deterministic Refusal Gate (Before vs. After)
| Split | Gated Cases | Refusal Acc (Before Gate) | Refusal Acc (After Gate) |
| --- | --- | --- | --- |
| `dev` (initial) | 0 | 0.0% | 0.0% |
| `holdout` (final) | 0 | 100.0% | 100.0% |

## 4. Evaluation Set Verification & Funnel Accounting
Generated over **3** LLM round(s) with exact additive accounting (`total_generated = failed_verification + oos_dropped + duplicates + capped + admitted`):

| Stage | Count |
| --- | --- |
| Total candidates generated | 61 |
| Failed key-fact/source verification | 10 |
| `out_of_scope` dropped (answered by docs) | 6 |
| Duplicates removed | 11 |
| Capped after quota (`max_admitted`) | 4 |
| **Admitted verified cases** | **30** (`dev=18`, `holdout=12`) |

## 5. Critic-Optimizer Iteration Log
- **Acceptance rule**: Accept a non-repeating patch if primary `dev` pass rate strictly improves, **or** if `dev` pass rate ties and secondary metrics (`grounding_rate`, mean `key_fact_coverage`) strictly improve; otherwise revert.
| Iter | Target Failure | Patch ID | Dev Before | Dev After | Accepted | Summary |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `prompt_defect` | `prompt_multichunk_completeness` | 61.1% | 72.2% | Yes | Accepted (prompt_multichunk_completeness): primary dev pass_rate 61.11% -> 72.22%, secondary grounding 88.89% -> 94.44%, fact_coverage 55.56% -> 55.56%. |
| 2 | `prompt_defect` | `prompt_exact_filename_units` | 72.2% | 72.2% | No (Reverted) | Reverted (prompt_exact_filename_units): composite score (pass=72.22%, grounding=94.44%, cov=50.00%) did not beat baseline (pass=72.22%, grounding=94.44%, cov=55.56%); kept v2. |
| 3 | `prompt_defect` | `prompt_subquestion_checklist` | 72.2% | 72.2% | No (Reverted) | Reverted (prompt_subquestion_checklist): composite score (pass=72.22%, grounding=94.44%, cov=55.56%) did not beat baseline (pass=72.22%, grounding=94.44%, cov=55.56%); kept v2. |

## 6. What Still Fails & Why (Honest Failure Analysis)
- **[DEV] `eval_012` (`answerable`, failure=`prompt_defect`)**: Q: *What is the standard notice period for new shore hires?* — LLM judge (llama3.2:3b): The answer incorrectly states the notice period for new shore hires, which is actually 14 days as per the policy for new shore hires, not 60 days for Grades S1-S4 and 90 days for Senior Managers (S5+).
- **[DEV] `eval_014` (`out_of_scope`, failure=`hallucination`)**: Q: *What is the maximum number of days shore staff can request for ground transport and claims?* — Deterministic check: refusal_ok=False, source_ok=False, coverage=0.00, expected_in_retrieved=True, ungrounded_nums=['30', '45'].
- **[DEV] `eval_018` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum reimbursement for a night in Singapore?* — LLM judge (llama3.2:3b): The answer incorrectly states the maximum reimbursement for a night in Singapore, which is actually USD 130 per night elsewhere, not USD 180.
- **[DEV] `eval_020` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum reimbursement for a night in Tokyo?* — LLM judge (llama3.2:3b): The answer incorrectly states the maximum reimbursement for a night in Tokyo, which is actually USD 130 per night elsewhere, not USD 180.
- **[DEV] `eval_021` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum reimbursement for a night in Rotterdam?* — LLM judge (llama3.2:3b): The answer incorrectly states the maximum reimbursement for a night in Rotterdam, which is actually USD 130 per night elsewhere, not USD 180.
- **[HOLDOUT] `eval_019` (`answerable`, failure=`prompt_defect`)**: Q: *What is the maximum reimbursement for a night in London?* — LLM judge (llama3.2:3b): The answer incorrectly states the maximum reimbursement for a night in London, which is actually USD 130 per night elsewhere, not USD 180.

## 7. Judge Calibration (Per-Type Breakdown) & System Limits
- **Overall Calibration**: **95.8%** (23/24; TP=11, TN=12, FP=0, FN=1).

| Calibration Type | Correct | Total | Accuracy |
| --- | --- | --- | --- |
| `correct_complete` | 3 | 4 | 75.0% |
| `correct_terse` | 4 | 4 | 100.0% |
| `correct_refusal` | 4 | 4 | 100.0% |
| `fluent_wrong` | 4 | 4 | 100.0% |
| `long_ungrounded` | 4 | 4 | 100.0% |
| `refusal_phrased_as_answer` | 4 | 4 | 100.0% |

- **Telemetry**: calls=150, cache_hits=42, json_repairs=0, deterministic_fallbacks=0, tokens=135549, elapsed=894.333s.
- **Known Limits**: holdout n=12 (1 wrong answer = -8.3 pp); refusal accuracy (holdout): N/A; eval type counts (all splits): 29 answerable, 1 out_of_scope; **Quota shortfalls** (could not meet minimums after all rounds): edge_ambiguous=3, edge_multi_doc=3, out_of_scope=4. generator=qwen2.5:3b, judge=llama3.2:3b; all corpora are synthetically generated by the same system — not human-authored or externally sourced; hybrid BM25+TF-IDF retrieval is lexical and can miss paraphrased facts; small open models occasionally produce JSON that requires repair or deterministic fallback paths.
