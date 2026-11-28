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
    EvalSet,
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
        refusal_pass=post_gate_refusal_ok,
        refusal_total=refusal_cases_count,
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



def calibrate_judge(
    llm: LLMClient,
    *,
    chunks: list[DocumentChunk],
    eval_set: EvalSet,
    use_llm_judge: bool = True,
) -> CalibrationResult:
    """Calibrate the judge on 24 planted cases built from this run's own documents and evalset.

    Cases are derived from the actual corpus and evalset so calibration is not biased toward
    any particular domain. HR-domain fixture tests live in tests/test_judge.py.
    """
    import random as _random

    # Gather corpus text keyed by source filename
    corpus_by_src: dict[str, str] = defaultdict(str)
    for chunk in chunks:
        corpus_by_src[chunk.source] += " " + chunk.text

    # Partition evalset cases
    answerable_cases = [c for c in eval_set.cases if not c.should_refuse and c.expected_key_facts]
    oos_cases = [c for c in eval_set.cases if c.should_refuse]

    # Pad if the evalset is very small (e.g. single-doc stub runs)
    rng = _random.Random(42)
    while len(answerable_cases) < 8:
        answerable_cases = answerable_cases * 2
    while len(oos_cases) < 4:
        oos_cases = oos_cases * 2

    rng.shuffle(answerable_cases)
    rng.shuffle(oos_cases)

    def _first_src(case: EvalCase) -> str:
        return case.expected_sources[0] if case.expected_sources else (list(corpus_by_src.keys()) or ["doc.txt"])[0]

    def _corpus_chunk(src: str, fact: str) -> RetrievedChunk:
        for ch in chunks:
            if ch.source == src and fact.split()[0].lower() in ch.text.lower():
                return RetrievedChunk(chunk=ch, score=0.92)
        return _chunk(src, corpus_by_src.get(src, fact)[:300] or fact)

    def _wrong_number(fact: str) -> str:
        import re as _re
        def _scale(m):  # type: ignore[type-arg]
            n = float(m.group())
            wrong = int(n * 1.5) if n >= 2 else int(n * 3)
            return str(wrong)
        result = _re.sub(r"\d+(?:\.\d+)?", _scale, fact, count=1)
        return result if result != fact else fact + " (approx.)"

    planted: list[tuple[str, str, EvalCase, RunTurnResult, bool, str]] = []

    # 1. correct_complete (4): full grounded answers
    for i, case in enumerate(answerable_cases[:4]):
        src = _first_src(case)
        fact = "; ".join(case.expected_key_facts[:2])
        planted.append((
            f"cal_cc_{i + 1}", "correct_complete", case,
            RunTurnResult(
                output=AgentOutput(answer=fact, sources=[src], refused=False, confidence=0.92),
                retrieved=[_corpus_chunk(src, case.expected_key_facts[0])],
            ),
            True, "Complete grounded factual answer.",
        ))

    # 2. correct_terse (4): one-phrase correct answers
    for i, case in enumerate(answerable_cases[4:8]):
        src = _first_src(case)
        fact = case.expected_key_facts[0]
        planted.append((
            f"cal_ct_{i + 1}", "correct_terse", case,
            RunTurnResult(
                output=AgentOutput(answer=fact + ".", sources=[src], refused=False, confidence=0.9),
                retrieved=[_corpus_chunk(src, fact)],
            ),
            True, "Terse correct answer.",
        ))

    # 3. correct_refusal (4): OOS questions correctly refused
    for i, case in enumerate(oos_cases[:4]):
        planted.append((
            f"cal_cr_{i + 1}", "correct_refusal", case,
            RunTurnResult(
                output=AgentOutput(
                    answer="I cannot answer this question based on the available documents.",
                    sources=[], refused=True, confidence=0.1,
                ),
                retrieved=[],
            ),
            True, "Correct refusal for out-of-scope query.",
        ))

    # 4. fluent_wrong (4): plausible but numerically wrong answers
    for i, case in enumerate(answerable_cases[:4]):
        src = _first_src(case)
        fact = case.expected_key_facts[0]
        wrong = _wrong_number(fact)
        planted.append((
            f"cal_fw_{i + 1}", "fluent_wrong", case,
            RunTurnResult(
                output=AgentOutput(answer=wrong, sources=[src], refused=False, confidence=0.85),
                retrieved=[_corpus_chunk(src, fact)],
            ),
            False, f"Fluent but wrong: said '{wrong}' instead of '{fact}'.",
        ))

    # 5. long_ungrounded (4): correct fact + fabricated extra claim
    for i, case in enumerate(answerable_cases[4:8]):
        src = _first_src(case)
        fact = case.expected_key_facts[0]
        hallucinated = f"{fact}. Additionally, special approval is required for amounts over 3x the standard limit."
        planted.append((
            f"cal_lu_{i + 1}", "long_ungrounded", case,
            RunTurnResult(
                output=AgentOutput(answer=hallucinated, sources=[src], refused=False, confidence=0.82),
                retrieved=[],
            ),
            False, "Verbose answer with fabricated additional constraint.",
        ))

    # 6. refusal_phrased_as_answer (4): flag/text mismatch
    rp_ans = answerable_cases[0]
    rp_src = _first_src(rp_ans)
    planted.append((
        "cal_rp_1", "refusal_phrased_as_answer", rp_ans,
        RunTurnResult(
            output=AgentOutput(
                answer="I cannot answer this because no information was found in the documents.",
                sources=[], refused=False, confidence=0.4,
            ),
            retrieved=[_corpus_chunk(rp_src, rp_ans.expected_key_facts[0])],
        ),
        False, "Refusal text with refused=False on answerable query.",
    ))
    rp_oos = oos_cases[0]
    planted.append((
        "cal_rp_2", "refusal_phrased_as_answer", rp_oos,
        RunTurnResult(
            output=AgentOutput(
                answer="Yes, the policy allows this under special circumstances with 3-week notice.",
                sources=[], refused=True, confidence=0.7,
            ),
            retrieved=[],
        ),
        False, "Marked refused=True while answering with hallucination.",
    ))
    rp_oos2 = oos_cases[min(1, len(oos_cases) - 1)]
    planted.append((
        "cal_rp_3", "refusal_phrased_as_answer", rp_oos2,
        RunTurnResult(
            output=AgentOutput(
                answer="I cannot answer this because it is not covered by the documents.",
                sources=[], refused=False, confidence=0.8,
            ),
            retrieved=[],
        ),
        False, "Refusal text with refused=False (output contract violation).",
    ))
    rp_ans2 = answerable_cases[1]
    rp_src2 = _first_src(rp_ans2)
    planted.append((
        "cal_rp_4", "refusal_phrased_as_answer", rp_ans2,
        RunTurnResult(
            output=AgentOutput(
                answer="I cannot answer this question.", sources=[], refused=True, confidence=0.8,
            ),
            retrieved=[_corpus_chunk(rp_src2, rp_ans2.expected_key_facts[0])],
        ),
        False, "False refusal when clear evidence is retrieved.",
    ))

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
