"""Tests for judge precedence, contradiction re-ask, refusal phrasing, and 24-case calibration."""

from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.judge import calibrate_judge, score_single_case
from forgeai.llm import LLMClient, StubBackend
from forgeai.runner import RunTurnResult
from forgeai.schemas import AgentOutput, DocumentChunk, EvalCase, RetrievedChunk


def test_deterministic_pass_precedence_never_calls_llm_judge(tmp_path: Path) -> None:
    def _hostile_judge(_m: str, _prompt: str, _j: bool) -> str:
        raise AssertionError("LLM judge should NOT be called when deterministic checks pass!")

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(_hostile_judge), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    case = EvalCase(
        id="e_det",
        category="answerable",
        question="How many days of annual leave?",
        expected_sources=["leave.md"],
        expected_key_facts=["24 days"],
        should_refuse=False,
    )
    turn = RunTurnResult(
        output=AgentOutput(
            answer="Shore staff receive 24 days of paid annual leave.",
            sources=["leave.md"],
            refused=False,
            confidence=0.95,
        ),
        retrieved=[
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id="c1",
                    source="leave.md",
                    file_type="md",
                    chunk_index=0,
                    text="Shore staff receive 24 days of paid annual leave.",
                ),
                score=0.9,
            )
        ],
    )
    score = score_single_case(case, turn, llm, use_llm_judge=True)
    assert score.passed is True
    assert score.used_llm_judge is False


def test_judge_contradiction_triggers_single_reask(tmp_path: Path) -> None:
    calls = {"n": 0}

    def _contradicting_judge(_m: str, prompt: str, _j: bool) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                '{"grounded": true, "correct": false, "refused_correctly": true, '
                '"rationale": "The agent answer correctly states the policy accurately."}'
            )
        assert "SELF-CONSISTENCY ALERT" in prompt
        return (
            '{"grounded": true, "correct": true, "refused_correctly": true, '
            '"rationale": "The agent answer correctly states the policy."}'
        )

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(
        cfg, StubBackend(_contradicting_judge), "qwen2.5:3b", "llama3.2:3b", use_cache=False
    )
    case = EvalCase(
        id="e_contra",
        category="answerable",
        question="What is the per diem?",
        expected_sources=["travel.txt"],
        expected_key_facts=["USD 75"],  # key_fact_coverage=0 -> invokes LLM judge
        should_refuse=False,
    )
    turn = RunTurnResult(
        output=AgentOutput(
            answer="The standard international per diem is USD 95 per day.",
            sources=["travel.txt"],
            refused=False,
            confidence=0.9,
        ),
        retrieved=[
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id="c1",
                    source="travel.txt",
                    file_type="txt",
                    chunk_index=0,
                    text="International per diem is USD 95 per day (USD 75 if hosted).",
                ),
                score=0.9,
            )
        ],
    )
    score = score_single_case(case, turn, llm, use_llm_judge=True)
    assert calls["n"] == 2
    assert score.contradiction_detected is True
    assert score.reasked_on_contradiction is True
    assert score.passed is True


def test_deterministic_judge_catches_hallucinated_number(tmp_path: Path) -> None:
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    case = EvalCase(
        id="e1",
        category="answerable",
        question="What is the meal allowance?",
        expected_sources=["travel.md"],
        expected_key_facts=["USD 45"],
        should_refuse=False,
    )
    turn = RunTurnResult(
        output=AgentOutput(
            answer="The meal allowance is USD 45 plus a USD 999 weekend bonus.",
            sources=["travel.md"],
            refused=False,
            confidence=0.9,
        ),
        retrieved=[
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id="c1",
                    source="travel.md",
                    file_type="md",
                    chunk_index=0,
                    text="The meal allowance is USD 45 per day.",
                ),
                score=0.9,
            )
        ],
    )
    score = score_single_case(case, turn, llm, use_llm_judge=False)
    assert score.passed is False
    assert score.deterministic.numbers_grounded is False
    assert "999" in score.deterministic.ungrounded_numbers
    assert score.failure_type == "hallucination"


def test_judge_calibration_24_cases_per_type(tmp_path: Path) -> None:
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    cal = calibrate_judge(llm, use_llm_judge=False)
    assert cal.total_samples >= 20
    assert cal.accuracy == 1.0
    assert len(cal.per_type) == 6
    assert all(pt.accuracy == 1.0 for pt in cal.per_type)


def test_alphanumeric_code_dn150_does_not_extract_substring_50(tmp_path: Path) -> None:
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    case = EvalCase(
        id="e_dn",
        category="answerable",
        question="What is the unit price of Ballast Butterfly Valve DN150 Actuator?",
        expected_sources=["spares.csv"],
        expected_key_facts=["760"],
        should_refuse=False,
    )
    turn = RunTurnResult(
        output=AgentOutput(
            answer="The Ballast Butterfly Valve DN150 Actuator costs USD 760.",
            sources=["spares.csv"],
            refused=False,
            confidence=0.95,
        ),
        retrieved=[
            RetrievedChunk(
                chunk=DocumentChunk(
                    chunk_id="c1",
                    source="spares.csv",
                    file_type="csv",
                    chunk_index=0,
                    text="part_id: PVS-205 | part_name: Ballast Butterfly Valve DN150 Actuator | unit_price_usd: 760",
                ),
                score=0.95,
            )
        ],
    )
    score = score_single_case(case, turn, llm, use_llm_judge=False)
    assert score.passed is True
    assert score.deterministic.ungrounded_numbers == []
