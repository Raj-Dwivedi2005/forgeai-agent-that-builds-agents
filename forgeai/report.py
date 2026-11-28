"""Requirement 7: Honest report.md and scorecard.json generator."""

from __future__ import annotations

import json
from pathlib import Path

from forgeai.schemas import (
    AgentDefinition,
    CalibrationResult,
    EvalSet,
    EvalSummary,
    GroundabilityReport,
    IngestionReport,
    IterationLog,
    LLMTelemetry,
    RequirementsDoc,
)


def write_run_artifacts(
    *,
    out_dir: Path,
    requirements: RequirementsDoc,
    ingestion_report: IngestionReport,
    groundability: GroundabilityReport,
    agent: AgentDefinition,
    eval_set: EvalSet,
    initial_dev_summary: EvalSummary,
    final_dev_summary: EvalSummary,
    holdout_summary: EvalSummary,
    calibration: CalibrationResult,
    iterations: list[IterationLog],
    telemetry: LLMTelemetry,
) -> tuple[Path, Path]:
    """Write scorecard.json and honest report.md into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_step_pp = round(100.0 / final_dev_summary.total_cases, 1) if final_dev_summary.total_cases else 0.0

    scorecard = {
        "agent_name": agent.name,
        "agent_version": agent.version,
        "models": {
            "provider": telemetry.provider,
            "generator_model": telemetry.generator_model,
            "judge_model": telemetry.judge_model,
            "same_model_family_warning": telemetry.same_model_family_warning,
        },
        "eval_funnel": eval_set.funnel.model_dump(mode="json"),
        "eval_counts": {
            "total_generated": eval_set.funnel.total_generated,
            "failed_verification": eval_set.funnel.failed_verification,
            "oos_dropped_answered_by_docs": eval_set.funnel.oos_dropped_answered_by_docs,
            "duplicates_removed": eval_set.funnel.duplicates_removed,
            "capped_after_quota": eval_set.funnel.capped_after_quota,
            "admitted": eval_set.funnel.admitted,
            "dev_count": final_dev_summary.total_cases,
            "holdout_count": holdout_summary.total_cases,
            "dev_one_case_pp": dev_step_pp,
        },
        "dev_initial": {
            "pass_rate": initial_dev_summary.pass_rate,
            "grounding_rate": initial_dev_summary.grounding_rate,
            "refusal_accuracy": initial_dev_summary.refusal_accuracy,
            "gate_stats": initial_dev_summary.gate_stats.model_dump(mode="json"),
            "failure_counts": initial_dev_summary.failure_counts,
        },
        "dev_final": {
            "pass_rate": final_dev_summary.pass_rate,
            "grounding_rate": final_dev_summary.grounding_rate,
            "refusal_accuracy": final_dev_summary.refusal_accuracy,
            "gate_stats": final_dev_summary.gate_stats.model_dump(mode="json"),
            "failure_counts": final_dev_summary.failure_counts,
        },
        "holdout": {
            "pass_rate": holdout_summary.pass_rate,
            "grounding_rate": holdout_summary.grounding_rate,
            "refusal_accuracy": holdout_summary.refusal_accuracy,
            "answerable_accuracy": holdout_summary.answerable_accuracy,
            "gate_stats": holdout_summary.gate_stats.model_dump(mode="json"),
            "failure_counts": holdout_summary.failure_counts,
        },
        "judge_calibration": calibration.model_dump(mode="json"),
        "iterations": [it.model_dump(mode="json") for it in iterations],
        "telemetry": telemetry.model_dump(mode="json"),
        "tournament_scores": agent.tournament_scores,
    }
    scorecard_path = out_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    funnel = eval_set.funnel
    lines: list[str] = [
        f"# ForgeAI Run Report: `{agent.name}`",
        "",
        "## 1. Executive Summary & Honest Scorecard",
        f"- **Brief**: {requirements.brief}",
        f"- **LLM Provider**: `{telemetry.provider}` | **Generator**: `{telemetry.generator_model}` | **Judge**: `{telemetry.judge_model}`",
    ]
    if telemetry.same_model_family_warning:
        lines.append(
            "- **WARNING**: Generator and judge share the same model family; self-preference bias risk is elevated."
        )
    lines.extend(
        [
            f"- **Dev Pass Rate**: {initial_dev_summary.pass_rate:.1%} (initial) -> **{final_dev_summary.pass_rate:.1%}** (final, {final_dev_summary.passed_cases}/{final_dev_summary.total_cases}; note: with `dev={final_dev_summary.total_cases}`, 1 case is ~{dev_step_pp:.1f} percentage points)",
            f"- **Holdout Pass Rate (Untuned)**: **{holdout_summary.pass_rate:.1%}** ({holdout_summary.passed_cases}/{holdout_summary.total_cases})",
            f"- **Holdout Grounding Rate**: {holdout_summary.grounding_rate:.1%} | **Holdout Refusal Accuracy**: {holdout_summary.refusal_accuracy:.1%}",
            f"- **Judge Calibration Accuracy**: **{calibration.accuracy:.1%}** ({calibration.correct_judgments}/{calibration.total_samples} planted cases; FP={calibration.false_positives}, FN={calibration.false_negatives})",
            "",
            "## 2. Document Ingestion & Groundability Guard",
            f"- Loaded **{ingestion_report.loaded_files}/{ingestion_report.total_files}** files ({ingestion_report.total_chunks} chunks).",
        ]
    )
    for f in ingestion_report.files:
        note = f" — {f.message}" if f.message else ""
        lines.append(f"  - `{f.filename}` ({f.file_type}): **{f.status}**, {f.chunks_created} chunks{note}")

    lines.extend(
        [
            "",
            f"- **Groundability Threshold**: {groundability.coverage_threshold:.2f}",
            f"- **Supported Topics ({len(groundability.supported_topics)})**: {', '.join(groundability.supported_topics) or '(none)'}",
            f"- **Unsupported Gaps Flagged & Added to Must-Refuse ({len(groundability.unsupported_topics)})**: {', '.join(groundability.unsupported_topics) or '(none)'}",
        ]
    )
    for tc in groundability.topics:
        status_label = "SUPPORTED" if tc.supported else "UNSUPPORTED -> MUST REFUSE"
        lines.append(f"  - **{tc.topic}**: {status_label} (score={tc.best_score:.2f}; {tc.reason})")

    lines.extend(
        [
            "",
            "## 3. Produced Agent Configuration & Refusal Gate",
            f"- **Retrieval**: `chunk_size={agent.retrieval.chunk_size}`, `chunk_overlap={agent.retrieval.chunk_overlap}`, `top_k={agent.retrieval.top_k}`, `hybrid_weight={agent.retrieval.hybrid_weight}`, `refusal_gate_min_score={agent.retrieval.refusal_gate_min_score}`",
            f"- **Attached Tools ({len(agent.tools)})**:",
        ]
    )
    if agent.tools:
        for t in agent.tools:
            lines.append(f"  - `{t.name}`: {t.justification} *(rule: {t.rule_matched})*")
    else:
        lines.append("  - *(None attached — pure document-grounded agent)*")

    lines.extend(
        [
            "",
            "### Deterministic Refusal Gate (Before vs. After)",
            "| Split | Gated Cases | Refusal Acc (Before Gate) | Refusal Acc (After Gate) |",
            "| --- | --- | --- | --- |",
            f"| `dev` (initial) | {initial_dev_summary.gate_stats.gated_cases} | {initial_dev_summary.gate_stats.refusal_accuracy_before_gate:.1%} | {initial_dev_summary.gate_stats.refusal_accuracy_after_gate:.1%} |",
            f"| `holdout` (final) | {holdout_summary.gate_stats.gated_cases} | {holdout_summary.gate_stats.refusal_accuracy_before_gate:.1%} | {holdout_summary.gate_stats.refusal_accuracy_after_gate:.1%} |",
        ]
    )

    if agent.tournament_scores:
        lines.append(f"\n- **Prompt Tournament**: winner=`{agent.tournament_winner_id}`, scores={agent.tournament_scores}")

    lines.extend(
        [
            "",
            "## 4. Evaluation Set Verification & Funnel Accounting",
            f"Generated over **{funnel.generation_rounds}** LLM round(s) with exact additive accounting (`total_generated = failed_verification + oos_dropped + duplicates + capped + admitted`):",
            "",
            "| Stage | Count |",
            "| --- | --- |",
            f"| Total candidates generated | {funnel.total_generated} |",
            f"| Failed key-fact/source verification | {funnel.failed_verification} |",
            f"| `out_of_scope` dropped (answered by docs) | {funnel.oos_dropped_answered_by_docs} |",
            f"| Duplicates removed | {funnel.duplicates_removed} |",
            f"| Capped after quota (`max_admitted`) | {funnel.capped_after_quota} |",
            f"| **Admitted verified cases** | **{funnel.admitted}** (`dev={final_dev_summary.total_cases}`, `holdout={holdout_summary.total_cases}`) |",
            "",
            "## 5. Critic-Optimizer Iteration Log",
            "- **Acceptance rule**: Accept a non-repeating patch if primary `dev` pass rate strictly improves, **or** if `dev` pass rate ties and secondary metrics (`grounding_rate`, mean `key_fact_coverage`) strictly improve; otherwise revert.",
        ]
    )
    if not iterations:
        lines.append("- No optimization patches required or executed.")
    else:
        lines.append("| Iter | Target Failure | Patch ID | Dev Before | Dev After | Accepted | Summary |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for it in iterations:
            lines.append(
                f"| {it.iteration} | `{it.target_failure_type}` | `{it.patch_id}` | {it.dev_score_before:.1%} | "
                f"{it.dev_score_after:.1%} | {'Yes' if it.accepted else 'No (Reverted)'} | {it.reason} |"
            )

    lines.extend(
        [
            "",
            "## 6. What Still Fails & Why (Honest Failure Analysis)",
        ]
    )
    all_failures = [s for s in (final_dev_summary.scores + holdout_summary.scores) if not s.passed]
    if not all_failures:
        lines.append("- All dev and holdout cases passed on this run.")
    else:
        for fail in all_failures[:12]:
            lines.append(
                f"- **[{fail.split.upper()}] `{fail.case_id}` (`{fail.category}`, failure=`{fail.failure_type}`)**: "
                f"Q: *{fail.question}* — {fail.rationale}"
            )
        if len(all_failures) > 12:
            lines.append(f"- *...and {len(all_failures) - 12} more failing cases in `scorecard.json`.*")

    lines.extend(
        [
            "",
            "## 7. Judge Calibration (Per-Type Breakdown) & System Limits",
            f"- **Overall Calibration**: **{calibration.accuracy:.1%}** ({calibration.correct_judgments}/{calibration.total_samples}; TP={calibration.true_positives}, TN={calibration.true_negatives}, FP={calibration.false_positives}, FN={calibration.false_negatives}).",
            "",
            "| Calibration Type | Correct | Total | Accuracy |",
            "| --- | --- | --- | --- |",
        ]
    )
    for pt in calibration.per_type:
        lines.append(f"| `{pt.sample_type}` | {pt.correct} | {pt.total} | {pt.accuracy:.1%} |")

    lines.extend(
        [
            "",
            f"- **Telemetry**: calls={telemetry.total_calls}, cache_hits={telemetry.cache_hits}, "
            f"json_repairs={telemetry.json_repairs}, deterministic_fallbacks={telemetry.deterministic_fallbacks}, "
            f"tokens={telemetry.total_tokens}, elapsed={telemetry.elapsed_sec}s.",
        ]
    )

    # Dynamic Known Limits generated from actual run data
    from collections import Counter as _Counter
    holdout_n = holdout_summary.total_cases
    holdout_pp = round(100.0 / holdout_n, 1) if holdout_n else 0.0
    type_counts = _Counter(c.category for c in eval_set.cases)
    type_summary = ", ".join(f"{v} {k}" for k, v in sorted(type_counts.items()))
    refusal_str = (
        f"{holdout_summary.refusal_pass}/{holdout_summary.refusal_total}"
        if holdout_summary.refusal_total
        else "N/A"
    )
    shortfall_str = ""
    if eval_set.quota_shortfalls:
        shortfall_str = (
            " **Quota shortfalls** (could not meet minimums after all rounds): "
            + ", ".join(f"{k}={v}" for k, v in sorted(eval_set.quota_shortfalls.items()))
            + "."
        )
    lines.append(
        f"- **Known Limits**: holdout n={holdout_n} (1 wrong answer = -{holdout_pp:.1f} pp); "
        f"refusal accuracy (holdout): {refusal_str}; "
        f"eval type counts (all splits): {type_summary};"
        + shortfall_str
        + f" generator={telemetry.generator_model}, judge={telemetry.judge_model}; "
        "all corpora are synthetically generated by the same system — not human-authored or "
        "externally sourced; hybrid BM25+TF-IDF retrieval is lexical and can miss paraphrased "
        "facts; small open models occasionally produce JSON that requires repair or deterministic "
        "fallback paths."
    )
    if telemetry.budget_stopped_early:
        lines.append(f"- **Budget Early Stop**: {telemetry.budget_stop_reason}")

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path, scorecard_path


def write_regression_report(
    *,
    out_path: Path,
    agent_name: str,
    before_summary: EvalSummary,
    after_summary: EvalSummary,
) -> None:
    """Stretch goal 5: write regression comparison report when documents change."""
    before_map = {s.case_id: s for s in before_summary.scores}
    after_map = {s.case_id: s for s in after_summary.scores}
    broken: list[str] = []
    fixed: list[str] = []
    for cid, b in before_map.items():
        a = after_map.get(cid)
        if not a:
            continue
        if b.passed and not a.passed:
            broken.append(f"- `{cid}`: {a.question} (now `{a.failure_type}`: {a.rationale})")
        elif not b.passed and a.passed:
            fixed.append(f"- `{cid}`: {a.question}")

    lines = [
        f"# ForgeAI Regression Report: `{agent_name}`",
        "",
        f"- **Baseline Pass Rate**: {before_summary.pass_rate:.1%} ({before_summary.passed_cases}/{before_summary.total_cases})",
        f"- **Updated Docs Pass Rate**: {after_summary.pass_rate:.1%} ({after_summary.passed_cases}/{after_summary.total_cases})",
        f"- **Newly Broken Cases ({len(broken)})**:",
        *(broken or ["- None"]),
        "",
        f"- **Newly Fixed Cases ({len(fixed)})**:",
        *(fixed or ["- None"]),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
