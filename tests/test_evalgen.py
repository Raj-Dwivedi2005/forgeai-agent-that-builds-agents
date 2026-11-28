"""Tests for eval generator verbatim verification, OOS label check, and exact funnel accounting."""

from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.evalgen import (
    _GeneratedCaseDraft,
    check_out_of_scope_against_docs,
    generate_eval_set,
    verify_eval_case,
)
from forgeai.ingestion import load_documents
from forgeai.llm import LLMClient, StubBackend
from forgeai.retrieval import HybridRetriever
from forgeai.schemas import RequirementsDoc


def test_verify_eval_case_drops_ungrounded_facts() -> None:
    source_texts = {"hr.txt": "Annual leave is 24 days per year. Meal cap is USD 45 per day."}

    bad = _GeneratedCaseDraft(
        category="answerable",
        question="What is the annual leave entitlement?",
        expected_sources=["hr.txt"],
        expected_key_facts=["30 days"],  # fabricated!
        should_refuse=False,
    )
    ok_bad, _ = verify_eval_case(bad, source_texts)
    assert ok_bad is False

    good = _GeneratedCaseDraft(
        category="answerable",
        question="What is the annual leave entitlement?",
        expected_sources=["hr.txt"],
        expected_key_facts=["24 days"],
        should_refuse=False,
    )
    ok_good, _ = verify_eval_case(good, source_texts)
    assert ok_good is True


def test_oos_label_checker_drops_question_answered_by_docs(tmp_path: Path) -> None:
    (tmp_path / "booking_sop.txt").write_text(
        "Internal enrolled students receive a 50% academic discount off daily_rate_usd for capstone projects.",
        encoding="utf-8",
    )
    chunks, _ = load_documents(tmp_path)
    retriever = HybridRetriever(chunks)
    is_oos, reason = check_out_of_scope_against_docs(
        "What is the academic discount for capstone projects?", retriever
    )
    assert is_oos is False
    assert "booking_sop.txt" in reason


def test_evalgen_produces_20_plus_cases_with_exact_additive_funnel(tmp_path: Path) -> None:
    (tmp_path / "leave.txt").write_text(
        "\n".join(
            [
                "Shore staff receive 24 days of paid annual leave each calendar year.",
                "Unused annual leave up to 5 days may be carried forward to Q1.",
                "Sick leave is capped at 12 paid days with a certificate after day 2.",
                "Maternity leave provides 26 weeks of full pay for permanent staff.",
                "Paternity leave provides 14 calendar days within 6 months of birth.",
                "Bereavement leave grants 5 paid days for immediate family members.",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "travel.md").write_text(
        "\n".join(
            [
                "Domestic meal allowance is capped at USD 45 per day with itemized receipts.",
                "International per diem allowance is USD 95 per day excluding alcohol.",
                "Economy airfare must be booked at least 14 days prior to departure.",
                "Hotel reimbursement ceiling is USD 180 per night in Tier-1 port cities.",
                "Mileage reimbursement for private vehicles is USD 0.62 per kilometer.",
                "Expense claims must be submitted within 30 days of return travel.",
            ]
        ),
        encoding="utf-8",
    )
    chunks, _ = load_documents(tmp_path)
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    req = RequirementsDoc(
        brief="HR leave and travel expense assistant.",
        scope="HR policies",
        audience="Shore staff",
        tone="Clear",
        unsupported_topics=["equity stock options"],
        must_refuse_topics=["equity stock options"],
    )
    eval_set = generate_eval_set(chunks, req, llm, seed=42)
    f = eval_set.funnel
    assert f.admitted == len(eval_set.cases)
    assert f.admitted >= 20
    assert (
        f.total_generated
        == f.failed_verification
        + f.oos_dropped_answered_by_docs
        + f.duplicates_removed
        + f.capped_after_quota
        + f.admitted
    )
    assert all(c.verified_grounding for c in eval_set.cases)
