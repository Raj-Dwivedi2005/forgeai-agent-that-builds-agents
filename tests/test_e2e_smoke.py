"""End-to-end smoke test and deterministic refusal gate test with stub LLM."""

from pathlib import Path

from typer.testing import CliRunner

from forgeai.cli import app, run_factory_pipeline
from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient, StubBackend
from forgeai.runner import AgentRunner
from forgeai.schemas import AgentDefinition, RetrievalConfig


def test_deterministic_refusal_gate_triggers_on_unsupported_and_low_conf(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "hr.txt").write_text(
        "Shore staff receive 24 days of annual leave per calendar year.", encoding="utf-8"
    )
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "stub-gen", "stub-judge", use_cache=False)
    agent = AgentDefinition(
        name="gate-test",
        brief="HR assistant",
        system_prompt="Answer HR questions.",
        must_refuse_topics=["cryptocurrency salary"],
        retrieval=RetrievalConfig(refusal_gate_min_score=0.22),
        doc_dir=str(docs_dir),
    )
    runner = AgentRunner(agent, llm=llm)

    turn_refuse = runner.answer("Can I get cryptocurrency salary disbursement?")
    assert turn_refuse.gate_triggered is True
    assert turn_refuse.output.refused is True
    assert turn_refuse.output.sources == []

    turn_low = runner.answer("What is the quantum gravity formula for Mars orbital mechanics?")
    assert turn_low.gate_triggered is True
    assert turn_low.output.refused is True


def test_end_to_end_pipeline_and_cli_with_stub(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "leave_policy.md").write_text(
        "\n".join(
            [
                "# Shore Staff Leave Policy",
                "Shore staff receive 24 days of paid annual leave per calendar year.",
                "Up to 5 unused annual leave days carry forward into Q1.",
                "Sick leave entitlement is 12 paid days per year with medical proof after 2 days.",
                "Maternity leave is 26 weeks full pay; paternity leave is 14 calendar days.",
                "Bereavement leave provides 5 paid days for immediate family.",
                "Probation notice period is 14 days; confirmed staff notice period is 60 days.",
            ]
        ),
        encoding="utf-8",
    )
    (docs_dir / "travel_policy.txt").write_text(
        "\n".join(
            [
                "Travel and Expense Policy for Shore Staff.",
                "Domestic meal cap is USD 45 per day with itemized receipts.",
                "International per diem is USD 95 per day excluding alcohol.",
                "Hotel reimbursement limit is USD 180 per night in Tier-1 cities.",
                "Flight tickets in economy must be booked 14 days ahead.",
                "Expense reports are due within 30 days of trip completion.",
            ]
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "run_out"
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache", seed=42)
    llm = LLMClient(cfg, StubBackend(), "stub-gen", "stub-judge", use_cache=False)

    report_path = run_factory_pipeline(
        brief="I need an assistant that answers HR leave and travel policy questions for shore staff, plus stock option vesting.",
        docs_dir=docs_dir,
        out_dir=out_dir,
        non_interactive=True,
        max_iterations=2,
        config=cfg,
        llm=llm,
    )

    assert report_path.exists()
    for expected in (
        "agent.yaml",
        "requirements.json",
        "groundability.json",
        "evalset.json",
        "scorecard.json",
        "calibration.json",
        "iterations.json",
        "report.md",
    ):
        assert (out_dir / expected).exists(), f"Missing artifact: {expected}"

    runner = CliRunner()
    chat_res = runner.invoke(
        app,
        ["chat", "--agent", str(out_dir / "agent.yaml"), "--query", "How many days of annual leave do shore staff get?"],
        env={"FORGEAI_PROVIDER": "stub"},
    )
    assert chat_res.exit_code == 0, chat_res.output
    assert "sources" in chat_res.output

    eval_res = runner.invoke(
        app,
        ["eval", "--agent", str(out_dir / "agent.yaml"), "--evalset", str(out_dir / "evalset.json"), "--split", "holdout"],
        env={"FORGEAI_PROVIDER": "stub"},
    )
    assert eval_res.exit_code == 0, eval_res.output
