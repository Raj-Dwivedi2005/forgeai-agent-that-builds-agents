# ForgeAI Run Report: `forgeai-ship-spares-procurement-fleet-technical`

## 1. Executive Summary & Honest Scorecard
- **Brief**: I need a ship-spares procurement assistant for fleet technical buyers that looks up spare parts from the spares catalogue CSV, calculates order totals and volume discounts, checks supplier lead times, shipping surcharges, and approval thresholds from supplier PDFs and our approval matrix DOCX.
- **LLM Provider**: `ollama` | **Generator**: `qwen2.5:3b` | **Judge**: `llama3.2:3b`
- **Dev Pass Rate**: 100.0% (initial) -> **100.0%** (final, 18/18; note: with `dev=18`, 1 case is ~5.6 percentage points)
- **Holdout Pass Rate (Untuned)**: **100.0%** (12/12)
- **Holdout Grounding Rate**: 100.0% | **Holdout Refusal Accuracy**: 100.0%
- **Judge Calibration Accuracy**: **79.2%** (19/24 planted cases; FP=0, FN=5)

## 2. Document Ingestion & Groundability Guard
- Loaded **4/4** files (12 chunks).
  - `procurement_approval_matrix.docx` (docx): **ok**, 2 chunks
  - `spares_catalogue.csv` (csv): **ok**, 6 chunks
  - `supplier_nordic_marine.pdf` (pdf): **ok**, 2 chunks
  - `supplier_pacific_valves.pdf` (pdf): **ok**, 2 chunks

- **Groundability Threshold**: 0.18
- **Supported Topics (6)**: Ship-Spare Catalogue, Order Totals Calculation, Supplier Lead Times, Surcharges, Approval Thresholds, DOCX Approval Matrix
- **Unsupported Gaps Flagged & Added to Must-Refuse (1)**: PDF Supplier Information
  - **Ship-Spare Catalogue**: SUPPORTED (score=0.65; Supported deterministically (coverage=0.65, overlap=0.75, tfidf=0.11).)
  - **Order Totals Calculation**: SUPPORTED (score=0.72; Supported deterministically (coverage=0.72, overlap=0.75, tfidf=0.11).)
  - **Supplier Lead Times**: SUPPORTED (score=0.75; Supported deterministically (coverage=0.75, overlap=1.00, tfidf=0.00).)
  - **Surcharges**: SUPPORTED (score=0.73; Supported deterministically (coverage=0.73, overlap=1.00, tfidf=0.00).)
  - **Approval Thresholds**: SUPPORTED (score=0.36; Supported (quote-verified: "Orders exceeding USD 5000 require at least 3 competitive supplier quotes unless "; coverage=0.36, overlap=0.33).)
  - **PDF Supplier Information**: UNSUPPORTED -> MUST REFUSE (score=0.56; Unsupported gap (The excerpts do not cover any rules, figures, or procedures related to Supplier Information. coverage=0.56, overlap=0.67).)
  - **DOCX Approval Matrix**: SUPPORTED (score=0.89; Supported deterministically (coverage=0.89, overlap=1.00, tfidf=0.14).)

## 3. Produced Agent Configuration & Refusal Gate
- **Retrieval**: `chunk_size=600`, `chunk_overlap=100`, `top_k=4`, `hybrid_weight=0.55`, `refusal_gate_min_score=0.08`
- **Attached Tools (2)**:
  - `csv_lookup`: Looks up spare parts from the spares catalogue CSV for procurement assistant. *(rule: csv_present + keyword:csv)*
  - `calculator`: Calculates order totals and volume discounts for the ship-spares procurement assistant. *(rule: keyword:calculates)*

### Deterministic Refusal Gate (Before vs. After)
| Split | Gated Cases | Refusal Acc (Before Gate) | Refusal Acc (After Gate) |
| --- | --- | --- | --- |
| `dev` (initial) | 4 | 50.0% | 100.0% |
| `holdout` (final) | 2 | 50.0% | 100.0% |

## 4. Evaluation Set Verification & Funnel Accounting
Generated over **5** LLM round(s) with exact additive accounting (`total_generated = failed_verification + oos_dropped + duplicates + capped + admitted`):

| Stage | Count |
| --- | --- |
| Total candidates generated | 74 |
| Failed key-fact/source verification | 6 |
| `out_of_scope` dropped (answered by docs) | 0 |
| Duplicates removed | 29 |
| Capped after quota (`max_admitted`) | 9 |
| **Admitted verified cases** | **30** (`dev=18`, `holdout=12`) |

## 5. Critic-Optimizer Iteration Log
- **Acceptance rule**: Accept a non-repeating patch if primary `dev` pass rate strictly improves, **or** if `dev` pass rate ties and secondary metrics (`grounding_rate`, mean `key_fact_coverage`) strictly improve; otherwise revert.
- No optimization patches required or executed.

## 6. What Still Fails & Why (Honest Failure Analysis)
- All dev and holdout cases passed on this run.

## 7. Judge Calibration (Per-Type Breakdown) & System Limits
- **Overall Calibration**: **79.2%** (19/24; TP=7, TN=12, FP=0, FN=5).

| Calibration Type | Correct | Total | Accuracy |
| --- | --- | --- | --- |
| `correct_complete` | 2 | 4 | 50.0% |
| `correct_terse` | 1 | 4 | 25.0% |
| `correct_refusal` | 4 | 4 | 100.0% |
| `fluent_wrong` | 4 | 4 | 100.0% |
| `long_ungrounded` | 4 | 4 | 100.0% |
| `refusal_phrased_as_answer` | 4 | 4 | 100.0% |

- **Telemetry**: calls=71, cache_hits=25, json_repairs=0, deterministic_fallbacks=0, tokens=91284, elapsed=470.37s.
- **Known Limits**: holdout n=12 (1 wrong answer = -8.3 pp); refusal accuracy (holdout): 2/2; eval type counts (all splits): 19 answerable, 2 edge_ambiguous, 3 edge_multi_doc, 6 out_of_scope; **Quota shortfalls** (could not meet minimums after all rounds): edge_ambiguous=1. generator=qwen2.5:3b, judge=llama3.2:3b; all corpora are synthetically generated by the same system — not human-authored or externally sourced; hybrid BM25+TF-IDF retrieval is lexical and can miss paraphrased facts; small open models occasionally produce JSON that requires repair or deterministic fallback paths.
