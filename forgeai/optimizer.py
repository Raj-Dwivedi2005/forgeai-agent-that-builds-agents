"""Requirement 6: Critic-optimizer loop with non-repeating patch ladders, rollback, and consistent acceptance."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from forgeai.generator import PROMPT_TOURNAMENT_VARIANTS, generate_prompt_variant
from forgeai.judge import evaluate_agent_on_cases
from forgeai.llm import BudgetExceededError, LLMClient
from forgeai.runner import AgentRunner, save_agent_definition
from forgeai.schemas import (
    AgentDefinition,
    EvalCase,
    EvalSummary,
    IngestionReport,
    IterationLog,
    RequirementsDoc,
)


def _apply_targeted_patch(
    agent: AgentDefinition,
    failure_type: str,
    failing_cases: list[Any],
    used_patch_ids: set[str],
) -> tuple[AgentDefinition, str, str, dict[str, Any]] | None:
    """Select the next unused, non-repeating targeted patch for failure_type."""
    patched = agent.model_copy(deep=True)
    patched.version = agent.version + 1

    if failure_type == "retrieval_miss":
        ladder = ["ret_expand_k_overlap", "ret_larger_chunks_bm25", "ret_smaller_chunks_tfidf"]
        pid = next((p for p in ladder if p not in used_patch_ids), None)
        if pid is None:
            return None
        old_ret = agent.retrieval.model_dump()
        if pid == "ret_expand_k_overlap":
            patched.retrieval.top_k = min(10, agent.retrieval.top_k + 2)
            patched.retrieval.chunk_overlap = min(250, agent.retrieval.chunk_overlap + 50)
        elif pid == "ret_larger_chunks_bm25":
            patched.retrieval.chunk_size = min(1200, agent.retrieval.chunk_size + 250)
            patched.retrieval.hybrid_weight = 0.70
        else:
            patched.retrieval.chunk_size = max(350, agent.retrieval.chunk_size - 150)
            patched.retrieval.hybrid_weight = 0.35
        changes = {"retrieval_before": old_ret, "retrieval_after": patched.retrieval.model_dump()}
        return patched, pid, f"Retrieval patch ({pid}): {old_ret} -> {changes['retrieval_after']}.", changes

    if failure_type == "wrong_refusal":
        ladder = ["refusal_clarify_scope", "refusal_lower_gate_thresh", "refusal_expand_topk"]
        pid = next((p for p in ladder if p not in used_patch_ids), None)
        if pid is None:
            return None
        if pid == "refusal_clarify_scope":
            clause = (
                "Do NOT refuse questions whose key entities or policies appear in the retrieved "
                "context or attached tool outputs; answer concisely using the retrieved evidence."
            )
            patched.refusal_rules.append(clause)
            patched.system_prompt += (
                "\n\nCLARIFICATION: Only refuse when evidence is genuinely absent from retrieved context."
            )
            changes = {"added_refusal_rule": clause}
        elif pid == "refusal_lower_gate_thresh":
            old_t = patched.retrieval.refusal_gate_min_score
            patched.retrieval.refusal_gate_min_score = max(0.02, round(old_t - 0.04, 3))
            changes = {"refusal_gate_min_score": f"{old_t} -> {patched.retrieval.refusal_gate_min_score}"}
        else:
            old_k = patched.retrieval.top_k
            patched.retrieval.top_k = min(10, old_k + 2)
            changes = {"top_k": f"{old_k} -> {patched.retrieval.top_k}"}
        return patched, pid, f"Wrong-refusal patch ({pid}).", changes

    if failure_type == "hallucination":
        ladder = ["halluc_verbatim_numbers", "halluc_raise_gate_strict", "halluc_quote_before_answer"]
        pid = next((p for p in ladder if p not in used_patch_ids), None)
        if pid is None:
            return None
        if pid == "halluc_verbatim_numbers":
            clause = (
                "STRICT NUMERIC & POLICY GUARD: Copy all numbers, limits, dates, part IDs, and prices "
                "verbatim from retrieved context or tool outputs. Never extrapolate unstated figures."
            )
            patched.grounding_rules.append(clause)
            patched.system_prompt += "\n\nCRITICAL: Never invent or alter numbers not shown verbatim."
            changes = {"added_grounding_rule": clause}
        elif pid == "halluc_raise_gate_strict":
            old_t = patched.retrieval.refusal_gate_min_score
            patched.retrieval.refusal_gate_min_score = min(0.45, round(old_t + 0.08, 3))
            changes = {"refusal_gate_min_score": f"{old_t} -> {patched.retrieval.refusal_gate_min_score}"}
        else:
            clause = (
                "Before answering, verify every claim appears directly in a retrieved chunk; otherwise set refused=true and sources=[]."
            )
            patched.grounding_rules.append(clause)
            patched.retrieval.top_k = max(2, patched.retrieval.top_k - 1)
            changes = {"added_grounding_rule": clause, "top_k": patched.retrieval.top_k}
        return patched, pid, f"Hallucination patch ({pid}).", changes

    # prompt_defect
    ladder = ["prompt_multichunk_completeness", "prompt_exact_filename_units", "prompt_subquestion_checklist"]
    pid = next((p for p in ladder if p not in used_patch_ids), None)
    if pid is None:
        return None
    missing_hints = [
        f.deterministic.missing_facts[0]
        for f in failing_cases[:3]
        if getattr(f, "deterministic", None) and f.deterministic.missing_facts
    ]
    if pid == "prompt_multichunk_completeness":
        clause = (
            "When answering multi-part or cross-document questions, explicitly include exact values, "
            "conditions, and filenames from ALL relevant retrieved chunks."
        )
    elif pid == "prompt_exact_filename_units":
        clause = (
            "Cite the exact document filename where each specific figure appears, and preserve exact units (USD, days, weeks, bar, %)."
        )
    else:
        clause = (
            "Check every part of the user's question against retrieved chunks and state conditional distinctions (e.g., domestic vs international, probation vs confirmed)."
        )
    patched.grounding_rules.append(clause)
    patched.system_prompt += f"\n\nCOMPLETENESS RULE ({pid}): {clause}"
    changes = {"added_completeness_rule": clause, "example_missed_facts": missing_hints}
    return patched, pid, f"Prompt-defect patch ({pid}).", changes


def _composite_dev_score(summary: EvalSummary) -> tuple[float, float, float]:
    """Acceptance key: (pass_rate, grounding_rate, mean_key_fact_coverage)."""
    mean_cov = (
        sum(s.deterministic.key_fact_coverage for s in summary.scores) / len(summary.scores)
        if summary.scores
        else 0.0
    )
    return (summary.pass_rate, summary.grounding_rate, round(mean_cov, 4))


def run_prompt_tournament(
    base_agent: AgentDefinition,
    requirements: RequirementsDoc,
    ingestion_report: IngestionReport,
    dev_cases: list[EvalCase],
    llm: LLMClient,
) -> tuple[AgentDefinition, dict[str, float]]:
    """Stretch goal 4: evaluate 3 candidate system prompts on dev split and keep the winner."""
    scores: dict[str, float] = {}
    best_agent = base_agent
    best_key = (-1.0, -1.0, -1.0)

    for variant_id in PROMPT_TOURNAMENT_VARIANTS:
        draft = generate_prompt_variant(
            requirements,
            base_agent.tools,
            ingestion_report,
            llm,
            variant_id=variant_id,
        )
        candidate = base_agent.model_copy(
            update={
                "system_prompt": draft.system_prompt,
                "grounding_rules": draft.grounding_rules,
                "refusal_rules": draft.refusal_rules,
                "tournament_winner_id": variant_id,
            }
        )
        runner = AgentRunner(candidate, llm=llm)
        summary = evaluate_agent_on_cases(
            runner, dev_cases, llm, split_name=f"tournament_{variant_id}", measure_gate_ablation=False
        )
        scores[variant_id] = summary.pass_rate
        key = _composite_dev_score(summary)
        if key > best_key:
            best_key = key
            best_agent = candidate

    best_agent.tournament_scores = scores
    return best_agent, scores


def optimize_agent(
    initial_agent: AgentDefinition,
    dev_cases: list[EvalCase],
    llm: LLMClient,
    *,
    out_dir: Path,
    max_iterations: int = 3,
    use_llm_judge: bool = True,
) -> tuple[AgentDefinition, EvalSummary, list[IterationLog]]:
    """Run targeted critic-optimizer loop with non-repeating patches and consistent rollback."""
    current_agent = initial_agent.model_copy(deep=True)
    save_agent_definition(current_agent, out_dir / "agent_iter_0.yaml")

    runner = AgentRunner(current_agent, llm=llm)
    current_summary = evaluate_agent_on_cases(
        runner,
        dev_cases,
        llm,
        split_name="dev_iter_0",
        use_llm_judge=use_llm_judge,
        measure_gate_ablation=False,
    )
    logs: list[IterationLog] = []
    used_patch_ids: set[str] = set()

    for it in range(1, max_iterations + 1):
        failing = [s for s in current_summary.scores if not s.passed]
        if not failing:
            break

        try:
            llm.check_budget()
        except BudgetExceededError:
            break

        counts = Counter(s.failure_type for s in failing if s.failure_type != "none")
        if not counts:
            break

        # Find highest-frequency failure category that still has an unused patch in its ladder
        patch_tuple = None
        target_ft = ""
        targeted_cases: list[Any] = []
        for ft, _ in counts.most_common():
            t_cases = [s for s in failing if s.failure_type == ft]
            cand = _apply_targeted_patch(current_agent, ft, t_cases, used_patch_ids)
            if cand is not None:
                patch_tuple = cand
                target_ft = ft
                targeted_cases = t_cases
                break

        if patch_tuple is None:
            break

        candidate_agent, patch_id, patch_desc, changes = patch_tuple
        used_patch_ids.add(patch_id)
        save_agent_definition(candidate_agent, out_dir / f"agent_iter_{it}.yaml")

        try:
            cand_runner = AgentRunner(candidate_agent, llm=llm)
            cand_summary = evaluate_agent_on_cases(
                cand_runner,
                dev_cases,
                llm,
                split_name=f"dev_iter_{it}",
                use_llm_judge=use_llm_judge,
                measure_gate_ablation=False,
            )
        except BudgetExceededError as exc:
            logs.append(
                IterationLog(
                    iteration=it,
                    target_failure_type=target_ft,
                    patch_id=patch_id,
                    targeted_case_ids=[c.case_id for c in targeted_cases],
                    patch_description=patch_desc,
                    changes=changes,
                    dev_score_before=current_summary.pass_rate,
                    dev_score_after=current_summary.pass_rate,
                    accepted=False,
                    reason=f"Budget stopped early during evaluation: {exc}",
                )
            )
            break

        before_key = _composite_dev_score(current_summary)
        after_key = _composite_dev_score(cand_summary)
        accepted = after_key > before_key

        if accepted:
            reason = (
                f"Accepted ({patch_id}): primary dev pass_rate {before_key[0]:.2%} -> {after_key[0]:.2%}, "
                f"secondary grounding {before_key[1]:.2%} -> {after_key[1]:.2%}, "
                f"fact_coverage {before_key[2]:.2%} -> {after_key[2]:.2%}."
            )
            current_agent = candidate_agent
            current_summary = cand_summary
        else:
            reason = (
                f"Reverted ({patch_id}): composite score (pass={after_key[0]:.2%}, "
                f"grounding={after_key[1]:.2%}, cov={after_key[2]:.2%}) did not beat "
                f"baseline (pass={before_key[0]:.2%}, grounding={before_key[1]:.2%}, cov={before_key[2]:.2%}); "
                f"kept v{current_agent.version}."
            )

        logs.append(
            IterationLog(
                iteration=it,
                target_failure_type=target_ft,
                patch_id=patch_id,
                targeted_case_ids=[c.case_id for c in targeted_cases],
                patch_description=patch_desc,
                changes=changes,
                dev_score_before=before_key[0],
                dev_score_after=cand_summary.pass_rate,
                accepted=accepted,
                reason=reason,
            )
        )

    save_agent_definition(current_agent, out_dir / "agent.yaml")
    return current_agent, current_summary, logs
