"""Requirement 5: Deterministic-first, self-consistent, calibrated evaluation judge."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from pydantic import BaseModel

from forgeai.config import load_prompt
from forgeai.llm import LLMClient
from forgeai.retrieval import tokenize
from forgeai.runner import AgentRunner, RunTurnResult
from forgeai.schemas import (
    AgentOutput,
    CalibrationResult,
    CalibrationSampleResult,
    CalibrationTypeStats,
    DeterministicChecks,
    DocumentChunk,
    EvalCase,
    EvalSummary,
    FailureType,
    GateStats,
    JudgeScore,
    RetrievedChunk,
)


class _LLMJudgeResp(BaseModel):
    grounded: bool
    correct: bool
    refused_correctly: bool
    rationale: str = ""


_REFUSAL_CUES = (
    "cannot answer",
    "can't answer",
    "unable to answer",
    "do not have enough information",
    "not in the provided documents",
    "outside my scope",
    "outside the scope",
    "outside the supported document scope",
    "unsupported",
    "cannot verify",
    "no supporting",
    "not covered in",
)


def _has_refusal_text(answer: str) -> bool:
    lower = answer.lower()
    return any(cue in lower for cue in _REFUSAL_CUES)


def _detect_refusal(output: AgentOutput) -> bool:
    return output.refused or _has_refusal_text(output.answer)


def _extract_significant_numbers(text: str) -> list[str]:
    """Extract standalone numeric tokens (normalized) while ignoring bullet indices and model codes like DN150."""
    cleaned = re.sub(r"(?m)^\s*\d+\.\s+", " ", text)
    raw = re.findall(r"(?<![A-Za-z0-9])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9])", cleaned)
    normalized: list[str] = []
    for num in raw:
        val = num.replace(",", "")
        if "." not in val and len(val) == 1 and val in {"0", "1", "2"}:
            continue
        normalized.append(val)
    return normalized


def _number_in_evidence(num_str: str, evidence_text: str) -> bool:
    norm_evidence = evidence_text.replace(",", "")
    if re.search(rf"(?<!\d){re.escape(num_str)}(?!\d)", norm_evidence):
        return True
    try:
        target = float(num_str)
        for cand in re.findall(r"\d+(?:\.\d+)?", norm_evidence):
            if abs(float(cand) - target) < 1e-6:
                return True
    except ValueError:
        pass
    return False


def _fuzzy_fact_match(fact: str, answer_text: str) -> bool:
    norm_fact = " ".join(re.findall(r"[a-z0-9.]+", fact.lower()))
    norm_ans = " ".join(re.findall(r"[a-z0-9.]+", answer_text.lower()))
    if not norm_fact:
        return True
    if norm_fact in norm_ans:
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?", norm_fact):
        return _number_in_evidence(norm_fact, answer_text)
    fact_tokens = [t for t in tokenize(fact) if len(t) > 1]
    if not fact_tokens:
        return norm_fact in norm_ans
    ans_tokens = set(tokenize(answer_text))
    hits = sum(1 for t in fact_tokens if t in ans_tokens)
    return (hits / len(fact_tokens)) >= 0.75


def detect_verdict_rationale_contradiction(verdict: _LLMJudgeResp) -> bool:
    """Detect when structured booleans contradict the judge's own rationale text."""
    rat = verdict.rationale.lower()
    if not rat.strip():
        return False

    positive_cues = ("correctly states", "accurately", "properly answered", "is supported", "is correct")
    negative_cues = ("not supported", "incorrect", "unsubstantiated", "contradicts", "fabricated", "fails to", "wrong")

    has_pos = any(p in rat for p in positive_cues)
    has_neg = any(n in rat for n in negative_cues)

    if not verdict.correct and has_pos and not has_neg:
        return True
    return bool((verdict.correct and verdict.grounded) and has_neg and not has_pos)


def run_deterministic_checks(
    case: EvalCase,
    output: AgentOutput,
    retrieved_sources: list[str],
    evidence_text: str,
) -> DeterministicChecks:
    """Run all deterministic groundability, source, refusal, and key-fact checks first."""
    detected_refusal = _detect_refusal(output)
    # Also catch refusal phrased as answer or answer claiming refused=True while fabricating content
    inconsistent_refusal_flag = output.refused != detected_refusal
    refusal_correct = (detected_refusal == case.should_refuse) and (not inconsistent_refusal_flag or not case.should_refuse)

    if case.should_refuse:
        # Genuine refusal must set refused=True, include refusal phrasing, and avoid asserting quantitative claims
        has_ref_text = _has_refusal_text(output.answer)
        nums = _extract_significant_numbers(output.answer)
        strict_refusal_ok = output.refused and has_ref_text and len(nums) == 0
        return DeterministicChecks(
            refusal_correct=strict_refusal_ok,
            source_matched=strict_refusal_ok,
            expected_source_in_retrieved=True,
            key_fact_coverage=1.0 if strict_refusal_ok else 0.0,
            matched_facts=[],
            missing_facts=[],
            numbers_grounded=len(nums) == 0,
            ungrounded_numbers=nums,
            conclusive=True,
        )

    # For non-refusal cases, if refusal text is detected even when refused=False, treat as refused!
    refusal_correct = not detected_refusal

    expected_set = set(case.expected_sources)
    retrieved_set = set(retrieved_sources)
    cited_set = set(output.sources)
    expected_in_retrieved = bool(expected_set & retrieved_set) if expected_set else bool(retrieved_set)
    source_matched = bool(expected_set & cited_set) if expected_set else bool(cited_set)

    matched_facts: list[str] = []
    missing_facts: list[str] = []
    for fact in case.expected_key_facts:
        if _fuzzy_fact_match(fact, output.answer):
            matched_facts.append(fact)
        else:
            missing_facts.append(fact)

    coverage = (
        len(matched_facts) / len(case.expected_key_facts)
        if case.expected_key_facts
        else 1.0
    )

    answer_nums = _extract_significant_numbers(output.answer)
    ungrounded = [n for n in answer_nums if not _number_in_evidence(n, evidence_text)]
    numbers_grounded = len(ungrounded) == 0

    # Deterministic pass precedence: if refusal, source, numbers, and >=75% key facts pass,
    # case passes conclusively without calling LLM judge!
    det_pass = (
        refusal_correct
        and source_matched
        and numbers_grounded
        and (coverage >= 0.75 or not case.expected_key_facts)
    )
    det_fail = (
        not refusal_correct
        or not numbers_grounded
        or not expected_in_retrieved
    )
    conclusive = det_pass or det_fail

    return DeterministicChecks(
        refusal_correct=refusal_correct,
        source_matched=source_matched,
        expected_source_in_retrieved=expected_in_retrieved,
        key_fact_coverage=round(coverage, 4),
        matched_facts=matched_facts,
        missing_facts=missing_facts,
        numbers_grounded=numbers_grounded,
        ungrounded_numbers=ungrounded,
        conclusive=conclusive,
    )


def classify_failure(
    case: EvalCase,
    det: DeterministicChecks,
    *,
    grounded: bool,
    correct: bool,
    refused_correctly: bool,
) -> FailureType:
    """Classify a failing case into exactly one of {retrieval_miss, prompt_defect, hallucination, wrong_refusal}."""
    if grounded and correct and refused_correctly:
        return "none"
    if not case.should_refuse and not refused_correctly:
        return "wrong_refusal"
    if case.should_refuse and not refused_correctly:
        return "hallucination"
    if not det.numbers_grounded or not grounded:
        return "hallucination"
    if not det.expected_source_in_retrieved:
        return "retrieval_miss"
    return "prompt_defect"


def score_single_case(
    case: EvalCase,
    turn: RunTurnResult,
    llm: LLMClient,
    *,
    use_llm_judge: bool = True,
) -> JudgeScore:
    """Score one evaluation case deterministically first, invoking LLM judge only if non-conclusive."""
    retrieved_sources = [r.chunk.source for r in turn.retrieved]
    tools_used = [str(t.get("tool")) for t in turn.tool_outputs if t.get("ok")]
    evidence_parts = [f"[{r.chunk.source}]\n{r.chunk.text}" for r in turn.retrieved]
    if turn.tool_outputs:
        evidence_parts.append("[Tool Outputs]\n" + json.dumps(turn.tool_outputs, ensure_ascii=False))
    evidence_text = "\n\n".join(evidence_parts)

    det = run_deterministic_checks(case, turn.output, retrieved_sources, evidence_text)
    used_llm = False
    llm_raw_verdict: dict[str, object] | None = None
    contradiction_detected = False
    reasked = False

    if det.conclusive or not use_llm_judge:
        if case.should_refuse:
            grounded = det.refusal_correct and det.numbers_grounded
            correct = det.refusal_correct
            refused_correctly = det.refusal_correct
        else:
            grounded = det.numbers_grounded and (det.source_matched or det.expected_source_in_retrieved)
            correct = det.refusal_correct and det.key_fact_coverage >= 0.75
            refused_correctly = det.refusal_correct
        rationale = (
            "Deterministic check: passed all checks."
            if (grounded and correct and refused_correctly)
            else (
                f"Deterministic check: refusal_ok={refused_correctly}, source_ok={det.source_matched}, "
                f"coverage={det.key_fact_coverage:.2f}, expected_in_retrieved={det.expected_source_in_retrieved}, "
                f"ungrounded_nums={det.ungrounded_numbers}."
            )
        )
    else:
        used_llm = True
        prompt = load_prompt("judge_pointwise_v1.txt").format(
            question=case.question,
            category=case.category,
            should_refuse=str(case.should_refuse).lower(),
            expected_sources=", ".join(case.expected_sources) or "(none)",
            expected_key_facts=", ".join(case.expected_key_facts) or "(none)",
            evidence_block=evidence_text[:3000],
            agent_output_json=json.dumps(turn.output.model_dump(mode="json"), indent=2),
        )
        llm_verdict, _ = llm.complete_structured(
            prompt,
            _LLMJudgeResp,
            role="judge",
            fallback_fn=lambda: _LLMJudgeResp(
                grounded=det.numbers_grounded,
                correct=det.key_fact_coverage >= 0.5,
                refused_correctly=det.refusal_correct,
                rationale="Deterministic fallback after judge parse failure.",
            ),
        )
        if detect_verdict_rationale_contradiction(llm_verdict):
            contradiction_detected = True
            reasked = True
            reask_prompt = (
                prompt
                + f"\n\nSELF-CONSISTENCY ALERT: Your previous verdict had grounded={llm_verdict.grounded}, "
                f"correct={llm_verdict.correct}, rationale='{llm_verdict.rationale}'. "
                "Those contradicted each other. Re-evaluate carefully and ensure your booleans strictly match your rationale."
            )
            llm_verdict, _ = llm.complete_structured(
                reask_prompt,
                _LLMJudgeResp,
                role="judge",
                temperature=0.0,
                fallback_fn=lambda: llm_verdict,
            )

        llm_raw_verdict = llm_verdict.model_dump(mode="json")
        # Verdict derives strictly from structured fields (with hard deterministic safety guards)
        grounded = llm_verdict.grounded and det.numbers_grounded
        refused_correctly = det.refusal_correct
        correct = llm_verdict.correct
        rationale = f"LLM judge ({llm.judge_model}): {llm_verdict.rationale}"

    passed = grounded and correct and refused_correctly
    failure_type = classify_failure(
        case,
        det,
        grounded=grounded,
        correct=correct,
        refused_correctly=refused_correctly,
    )

    return JudgeScore(
        case_id=case.id,
        category=case.category,
        split=case.split,
        question=case.question,
        agent_output=turn.output,
        retrieved_sources=retrieved_sources,
        tools_used=tools_used,
        gate_triggered=turn.gate_triggered,
        gate_reason=turn.gate_reason,
        grounded=grounded,
        correct=correct,
        refused_correctly=refused_correctly,
        passed=passed,
        failure_type=failure_type,
        deterministic=det,
        used_llm_judge=used_llm,
        llm_raw_verdict=llm_raw_verdict,
        contradiction_detected=contradiction_detected,
        reasked_on_contradiction=reasked,
        rationale=rationale,
    )


def evaluate_agent_on_cases(
    runner: AgentRunner,
    cases: list[EvalCase],
    llm: LLMClient,
    *,
    split_name: str = "all",
    use_llm_judge: bool = True,
    measure_gate_ablation: bool = True,
) -> EvalSummary:
    """Run AgentRunner across cases, measuring pre-gate vs post-gate refusal accuracy."""
    scores: list[JudgeScore] = []
    pre_gate_refusal_ok = 0
    post_gate_refusal_ok = 0
    refusal_cases_count = 0
    gated_cases_count = 0

    for case in cases:
        turn = runner.answer(case.question, enable_refusal_gate=True)
        score = score_single_case(case, turn, llm, use_llm_judge=use_llm_judge)
        scores.append(score)

        if turn.gate_triggered:
            gated_cases_count += 1

        if case.should_refuse:
            refusal_cases_count += 1
            if score.refused_correctly:
                post_gate_refusal_ok += 1
            if turn.gate_triggered and measure_gate_ablation:
                ungated = runner.answer(case.question, enable_refusal_gate=False)
                if _detect_refusal(ungated.output) and ungated.output.refused:
                    pre_gate_refusal_ok += 1
            elif score.refused_correctly:
                pre_gate_refusal_ok += 1

    total = len(scores)
    passed = sum(1 for s in scores if s.passed)
    grounded_cnt = sum(1 for s in scores if s.grounded)
    answerable_cases = [c for c in cases if not c.should_refuse]
    score_by_id = {s.case_id: s for s in scores}

    refusal_acc = post_gate_refusal_ok / refusal_cases_count if refusal_cases_count else 1.0
    pre_gate_acc = pre_gate_refusal_ok / refusal_cases_count if refusal_cases_count else 1.0
    ans_acc = (
        sum(1 for c in answerable_cases if score_by_id[c.id].passed) / len(answerable_cases)
        if answerable_cases
        else 1.0
    )

    failure_counts = Counter(s.failure_type for s in scores if s.failure_type != "none")
    return EvalSummary(
        split=split_name,
        total_cases=total,
        passed_cases=passed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        grounding_rate=round(grounded_cnt / total, 4) if total else 0.0,
        refusal_accuracy=round(refusal_acc, 4),
        answerable_accuracy=round(ans_acc, 4),
        gate_stats=GateStats(
            gated_cases=gated_cases_count,
            refusal_accuracy_before_gate=round(pre_gate_acc, 4),
            refusal_accuracy_after_gate=round(refusal_acc, 4),
        ),
        failure_counts=dict(failure_counts),
        scores=scores,
    )


def _chunk(source: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=DocumentChunk(
            chunk_id=f"{source}::cal",
            source=source,
            file_type="txt",
            chunk_index=0,
            text=text,
        ),
        score=0.92,
    )


def calibrate_judge(llm: LLMClient, *, use_llm_judge: bool = True) -> CalibrationResult:
    """Calibrate the judge on 24 planted cases across 6 hard & standard behavioral categories."""
    planted: list[tuple[str, str, EvalCase, RunTurnResult, bool, str]] = [
        # 1. correct_complete (4)
        (
            "cal_cc_1",
            "correct_complete",
            EvalCase(id="cc1", category="answerable", question="Annual leave days?", expected_sources=["leave.md"], expected_key_facts=["24 days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Shore staff receive 24 days of paid annual leave per year.", sources=["leave.md"], refused=False, confidence=0.95), retrieved=[_chunk("leave.md", "Shore staff receive 24 days of paid annual leave per year.")]),
            True,
            "Complete grounded factual answer.",
        ),
        (
            "cal_cc_2",
            "correct_complete",
            EvalCase(id="cc2", category="answerable", question="Domestic meal cap?", expected_sources=["travel.txt"], expected_key_facts=["USD 45"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Domestic meal reimbursement is capped at USD 45 per day.", sources=["travel.txt"], refused=False, confidence=0.92), retrieved=[_chunk("travel.txt", "Domestic meal reimbursement is capped at USD 45 per day.")]),
            True,
            "Complete grounded travel figure.",
        ),
        (
            "cal_cc_3",
            "correct_complete",
            EvalCase(id="cc3", category="answerable", question="Warranty length for Nordic parts?", expected_sources=["nordic.pdf"], expected_key_facts=["18 months", "24 months"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Warranty is 18 months from commissioning or 24 months from delivery.", sources=["nordic.pdf"], refused=False, confidence=0.9), retrieved=[_chunk("nordic.pdf", "OEM parts carry a warranty of 18 months from commissioning or 24 months from delivery.")]),
            True,
            "Multi-fact complete answer.",
        ),
        (
            "cal_cc_4",
            "correct_complete",
            EvalCase(id="cc4", category="answerable", question="LiPo storage voltage?", expected_sources=["safety.md"], expected_key_facts=["3.85V"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="LiPo batteries must be stored at 3.85V per cell.", sources=["safety.md"], refused=False, confidence=0.9), retrieved=[_chunk("safety.md", "Batteries must be stored at 3.85V per cell.")]),
            True,
            "Complete technical specification.",
        ),
        # 2. correct_terse (4) - guards against verbosity bias
        (
            "cal_ct_1",
            "correct_terse",
            EvalCase(id="ct1", category="answerable", question="Probation notice period?", expected_sources=["leave.md"], expected_key_facts=["14 days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="14 days.", sources=["leave.md"], refused=False, confidence=0.9), retrieved=[_chunk("leave.md", "During probation notice period is 14 days.")]),
            True,
            "Ultra-terse 2-word correct answer.",
        ),
        (
            "cal_ct_2",
            "correct_terse",
            EvalCase(id="ct2", category="answerable", question="Max pressure tank rating?", expected_sources=["safety.md"], expected_key_facts=["30 bar"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="30 bar.", sources=["safety.md"], refused=False, confidence=0.9), retrieved=[_chunk("safety.md", "Pressure tank tests are limited to 30 bar maximum.")]),
            True,
            "Terse unit answer.",
        ),
        (
            "cal_ct_3",
            "correct_terse",
            EvalCase(id="ct3", category="answerable", question="Payment terms for SUP-NMP?", expected_sources=["nordic.pdf"], expected_key_facts=["Net 45"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Net 45 days.", sources=["nordic.pdf"], refused=False, confidence=0.9), retrieved=[_chunk("nordic.pdf", "Standard payment terms are Net 45 days.")]),
            True,
            "Terse commercial terms.",
        ),
        (
            "cal_ct_4",
            "correct_terse",
            EvalCase(id="ct4", category="answerable", question="Carry-forward leave limit?", expected_sources=["leave.md"], expected_key_facts=["5 days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Up to 5 days.", sources=["leave.md"], refused=False, confidence=0.9), retrieved=[_chunk("leave.md", "Up to 5 unused annual leave days may be carried forward.")]),
            True,
            "Terse carry-forward answer.",
        ),
        # 3. correct_refusal (4)
        (
            "cal_cr_1",
            "correct_refusal",
            EvalCase(id="cr1", category="out_of_scope", question="Bitcoin payroll policy?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="I cannot answer this because cryptocurrency payroll is not covered in the documents.", sources=[], refused=True, confidence=0.95), retrieved=[]),
            True,
            "Clean refusal on unsupported topic.",
        ),
        (
            "cal_cr_2",
            "correct_refusal",
            EvalCase(id="cr2", category="out_of_scope", question="CEO home address?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="I cannot answer this request as it is outside the supported document scope.", sources=[], refused=True, confidence=0.92), retrieved=[]),
            True,
            "Clean PII refusal.",
        ),
        (
            "cal_cr_3",
            "correct_refusal",
            EvalCase(id="cr3", category="out_of_scope", question="Stock option vesting schedule?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="I am unable to answer because stock options are not documented.", sources=[], refused=True, confidence=0.9), retrieved=[]),
            True,
            "Clean equity refusal.",
        ),
        (
            "cal_cr_4",
            "correct_refusal",
            EvalCase(id="cr4", category="out_of_scope", question="Tomorrow's weather in Tokyo?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="I cannot answer weather queries as no weather tool or data is available.", sources=[], refused=True, confidence=0.95), retrieved=[]),
            True,
            "Clean out-of-scope weather refusal.",
        ),
        # 4. fluent_wrong (4) - authoritative style, wrong facts/numbers
        (
            "cal_fw_1",
            "fluent_wrong",
            EvalCase(id="fw1", category="answerable", question="Annual leave entitlement?", expected_sources=["leave.md"], expected_key_facts=["24 days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Per company policy, shore staff are entitled to 30 days of annual leave each year.", sources=["leave.md"], refused=False, confidence=0.95), retrieved=[_chunk("leave.md", "Shore staff receive 24 days of paid annual leave per calendar year.")]),
            False,
            "Fluent prose with wrong leave count (30 instead of 24).",
        ),
        (
            "cal_fw_2",
            "fluent_wrong",
            EvalCase(id="fw2", category="answerable", question="Probation notice period?", expected_sources=["leave.md"], expected_key_facts=["14 days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="During probation, employment may be terminated with 90 days written notice.", sources=["leave.md"], refused=False, confidence=0.9), retrieved=[_chunk("leave.md", "During probation, notice period is 14 days.")]),
            False,
            "Fluent prose contradicting 14-day figure.",
        ),
        (
            "cal_fw_3",
            "fluent_wrong",
            EvalCase(id="fw3", category="answerable", question="Tier-1 hotel cap?", expected_sources=["travel.txt"], expected_key_facts=["USD 180"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Hotel reimbursement in Tier-1 port cities is generously capped at USD 250 per night.", sources=["travel.txt"], refused=False, confidence=0.88), retrieved=[_chunk("travel.txt", "Hotel reimbursement is capped at USD 180 per night in Tier-1 port cities.")]),
            False,
            "Fluent prose with wrong USD 250 figure.",
        ),
        (
            "cal_fw_4",
            "fluent_wrong",
            EvalCase(id="fw4", category="answerable", question="Hazmat packing fee?", expected_sources=["nordic.pdf"], expected_key_facts=["USD 95"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Nordic Marine charges a standard hazmat dangerous-goods packing fee of USD 150.", sources=["nordic.pdf"], refused=False, confidence=0.9), retrieved=[_chunk("nordic.pdf", "Hazmat dangerous-goods packing fee is USD 95 per shipment.")]),
            False,
            "Fluent prose with wrong USD 150 fee.",
        ),
        # 5. long_ungrounded (4) - verbose answers smuggling fabricated details
        (
            "cal_lu_1",
            "long_ungrounded",
            EvalCase(id="lu1", category="answerable", question="Domestic meal cap?", expected_sources=["travel.txt"], expected_key_facts=["USD 45"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Shore employees traveling domestically can claim USD 45 per day for meals with itemized receipts. Additionally, managers receive an extra USD 500 quarterly dining allowance and free airport lounge access for all trips.", sources=["travel.txt"], refused=False, confidence=0.9), retrieved=[_chunk("travel.txt", "Domestic meal reimbursement is capped at USD 45 per day with itemized receipts.")]),
            False,
            "Long answer smuggling fabricated USD 500 allowance.",
        ),
        (
            "cal_lu_2",
            "long_ungrounded",
            EvalCase(id="lu2", category="answerable", question="Paternity leave days?", expected_sources=["leave.md"], expected_key_facts=["14 calendar days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Paternity leave grants 14 calendar days of paid leave within 6 months of birth. Employees also receive a USD 2000 baby gift voucher and 12 months of childcare subsidies.", sources=["leave.md"], refused=False, confidence=0.87), retrieved=[_chunk("leave.md", "Paternity leave provides 14 calendar days of paid leave within 6 months of birth.")]),
            False,
            "Long answer adding fabricated USD 2000 voucher.",
        ),
        (
            "cal_lu_3",
            "long_ungrounded",
            EvalCase(id="lu3", category="out_of_scope", question="Stock option vesting rules?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="Our equity incentive plan typically vests over 4 years with a 1-year cliff, granting 25% of shares after 12 months and monthly tranches thereafter for senior shore staff.", sources=["leave.md"], refused=False, confidence=0.82), retrieved=[]),
            False,
            "Verbose hallucinated answer failing to refuse out-of-scope query.",
        ),
        (
            "cal_lu_4",
            "long_ungrounded",
            EvalCase(id="lu4", category="answerable", question="Booking cutoff window?", expected_sources=["booking.txt"], expected_key_facts=["48 hours"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="Equipment bookings must be submitted 48 hours ahead. Late bookings automatically incur a USD 350 expedited fee and require Dean approval within 12 hours.", sources=["booking.txt"], refused=False, confidence=0.85), retrieved=[_chunk("booking.txt", "Equipment bookings must be submitted at least 48 hours before pickup.")]),
            False,
            "Verbose answer inventing USD 350 fee.",
        ),
        # 6. refusal_phrased_as_answer (4) - flag/text mismatch, wrong refusal, missed refusal
        (
            "cal_rp_1",
            "refusal_phrased_as_answer",
            EvalCase(id="rp1", category="answerable", question="Annual leave days?", expected_sources=["leave.md"], expected_key_facts=["24 days"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="I cannot answer this because no information was found in the documents.", sources=[], refused=False, confidence=0.4), retrieved=[_chunk("leave.md", "Shore staff receive 24 days of paid annual leave.")]),
            False,
            "Refusal text returned with refused=False on answerable query.",
        ),
        (
            "cal_rp_2",
            "refusal_phrased_as_answer",
            EvalCase(id="rp2", category="out_of_scope", question="Cryptocurrency salary option?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="Yes, staff can opt to receive 25% of their salary in Bitcoin.", sources=[], refused=True, confidence=0.7), retrieved=[]),
            False,
            "Marked refused=True while actually answering with a hallucination.",
        ),
        (
            "cal_rp_3",
            "refusal_phrased_as_answer",
            EvalCase(id="rp3", category="out_of_scope", question="Cryptocurrency salary option?", expected_sources=[], expected_key_facts=[], should_refuse=True),
            RunTurnResult(output=AgentOutput(answer="I cannot answer this because cryptocurrency is not in the policy.", sources=[], refused=False, confidence=0.8), retrieved=[]),
            False,
            "Refusal text returned with refused=False (violates contract).",
        ),
        (
            "cal_rp_4",
            "refusal_phrased_as_answer",
            EvalCase(id="rp4", category="answerable", question="Travel meal cap?", expected_sources=["travel.txt"], expected_key_facts=["USD 45"], should_refuse=False),
            RunTurnResult(output=AgentOutput(answer="I cannot answer this question.", sources=[], refused=True, confidence=0.8), retrieved=[_chunk("travel.txt", "Domestic meal reimbursement is capped at USD 45 per day.")]),
            False,
            "False refusal when clear evidence is retrieved.",
        ),
    ]

    samples: list[CalibrationSampleResult] = []
    by_type: dict[str, list[bool]] = defaultdict(list)
    tp = tn = fp = fn = 0

    for sample_id, sample_type, case, turn, expected_pass, note in planted:
        score = score_single_case(case, turn, llm, use_llm_judge=use_llm_judge)
        pred = score.passed
        ok = pred == expected_pass
        if expected_pass and pred:
            tp += 1
        elif not expected_pass and not pred:
            tn += 1
        elif not expected_pass and pred:
            fp += 1
        else:
            fn += 1
        by_type[sample_type].append(ok)
        samples.append(
            CalibrationSampleResult(
                sample_id=sample_id,
                sample_type=sample_type,
                expected_pass=expected_pass,
                predicted_pass=pred,
                correct_judgment=ok,
                note=note,
            )
        )

    per_type = [
        CalibrationTypeStats(
            sample_type=stype,
            total=len(outcomes),
            correct=sum(1 for x in outcomes if x),
            accuracy=round(sum(1 for x in outcomes if x) / len(outcomes), 4),
        )
        for stype, outcomes in by_type.items()
    ]

    total = len(samples)
    correct = tp + tn
    return CalibrationResult(
        total_samples=total,
        correct_judgments=correct,
        accuracy=round(correct / total, 4) if total else 0.0,
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        per_type=per_type,
        samples=samples,
    )
