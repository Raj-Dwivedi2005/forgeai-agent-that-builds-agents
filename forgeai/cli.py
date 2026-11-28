"""ForgeAI Command-Line Interface and end-to-end pipeline orchestrator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from forgeai.config import ForgeConfig, set_global_seed
from forgeai.evalgen import generate_eval_set
from forgeai.generator import generate_agent
from forgeai.groundability import evaluate_groundability
from forgeai.ingestion import load_documents
from forgeai.intake import run_intake
from forgeai.judge import calibrate_judge, evaluate_agent_on_cases
from forgeai.llm import LLMClient
from forgeai.optimizer import optimize_agent, run_prompt_tournament
from forgeai.report import write_regression_report, write_run_artifacts
from forgeai.retrieval import HybridRetriever
from forgeai.runner import AgentRunner, load_agent_definition, save_agent_definition
from forgeai.schemas import EvalSet

app = typer.Typer(
    name="forgeai",
    help="ForgeAI: The Agent That Builds Agents.",
    add_completion=False,
)
console = Console()


def run_factory_pipeline(
    *,
    brief: str,
    docs_dir: Path,
    out_dir: Path,
    non_interactive: bool = True,
    approve: bool = False,
    max_questions: int = 3,
    max_iterations: int = 3,
    tournament: bool = False,
    config: ForgeConfig | None = None,
    llm: LLMClient | None = None,
) -> Path:
    """Execute the complete ForgeAI factory pipeline end-to-end and return report.md path."""
    cfg = config or ForgeConfig.from_env()
    set_global_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = llm or LLMClient.from_config(cfg)
    console.print(
        f"[bold cyan]ForgeAI LLM[/]: provider=[green]{client.telemetry.provider}[/], "
        f"generator=[green]{client.generator_model}[/], judge=[green]{client.judge_model}[/]"
    )
    if client.telemetry.same_model_family_warning:
        console.print(
            "[yellow]Warning:[/] Generator and judge share the same model family; self-preference defense weakened."
        )

    # 1. Ingestion
    chunks, ingestion_report = load_documents(docs_dir)
    (out_dir / "ingestion.json").write_text(
        ingestion_report.model_dump_json(indent=2), encoding="utf-8"
    )
    console.print(
        f"[bold]Ingested[/] {ingestion_report.loaded_files}/{ingestion_report.total_files} files "
        f"({ingestion_report.total_chunks} chunks)."
    )

    # 2. Intake interviewer
    requirements = run_intake(
        brief,
        chunks,
        ingestion_report,
        client,
        non_interactive=non_interactive,
        max_questions=max_questions,
        approve=approve,
    )

    # 3. Groundability guard
    retriever = HybridRetriever(chunks)
    groundability_report, requirements = evaluate_groundability(
        brief,
        requirements,
        retriever,
        client,
        coverage_threshold=cfg.groundability_threshold,
    )
    (out_dir / "requirements.json").write_text(
        requirements.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "groundability.json").write_text(
        groundability_report.model_dump_json(indent=2), encoding="utf-8"
    )
    console.print(
        f"[bold]Groundability[/]: supported={len(groundability_report.supported_topics)}, "
        f"unsupported_gaps={len(groundability_report.unsupported_topics)}"
    )

    # 4. Agent generator
    agent = generate_agent(requirements, docs_dir, ingestion_report, client)
    save_agent_definition(agent, out_dir / "agent_initial.yaml")
    console.print(
        f"[bold]Generated Agent[/]: `{agent.name}` with {len(agent.tools)} tool(s): "
        f"{[t.name for t in agent.tools]}"
    )

    # 5. Eval generator
    eval_set = generate_eval_set(chunks, requirements, client, seed=cfg.seed)
    (out_dir / "evalset.json").write_text(eval_set.model_dump_json(indent=2), encoding="utf-8")
    dev_cases = [c for c in eval_set.cases if c.split == "dev"]
    holdout_cases = [c for c in eval_set.cases if c.split == "holdout"]
    console.print(
        f"[bold]EvalSet[/]: generated={eval_set.total_generated}, dropped={eval_set.dropped_unverified}, "
        f"verified={len(eval_set.cases)} (dev={len(dev_cases)}, holdout={len(holdout_cases)})"
    )

    # 6. Judge calibration
    calibration = calibrate_judge(client, chunks=chunks, eval_set=eval_set)
    (out_dir / "calibration.json").write_text(
        calibration.model_dump_json(indent=2), encoding="utf-8"
    )
    console.print(
        f"[bold]Judge Calibration[/]: {calibration.accuracy:.1%} "
        f"({calibration.correct_judgments}/{calibration.total_samples})"
    )

    # Optional Prompt Tournament (Stretch Goal 4)
    if tournament and dev_cases:
        agent, t_scores = run_prompt_tournament(agent, requirements, ingestion_report, dev_cases, client)
        console.print(f"[bold]Prompt Tournament[/]: winner={agent.tournament_winner_id}, scores={t_scores}")

    # Initial dev baseline
    init_runner = AgentRunner(agent, llm=client)
    initial_dev_summary = evaluate_agent_on_cases(init_runner, dev_cases, client, split_name="dev_initial")

    # 7. Critic-optimizer loop
    final_agent, final_dev_summary, iterations = optimize_agent(
        agent,
        dev_cases,
        client,
        out_dir=out_dir,
        max_iterations=max_iterations,
    )
    (out_dir / "iterations.json").write_text(
        json.dumps([it.model_dump(mode="json") for it in iterations], indent=2),
        encoding="utf-8",
    )

    # 8. Holdout evaluation (never tuned against)
    final_runner = AgentRunner(final_agent, llm=client)
    holdout_summary = evaluate_agent_on_cases(
        final_runner, holdout_cases, client, split_name="holdout"
    )
    (out_dir / "dev_scores.json").write_text(
        final_dev_summary.model_dump_json(indent=2), encoding="utf-8"
    )
    (out_dir / "holdout_scores.json").write_text(
        holdout_summary.model_dump_json(indent=2), encoding="utf-8"
    )

    # 9. Honest report
    report_path, _ = write_run_artifacts(
        out_dir=out_dir,
        requirements=requirements,
        ingestion_report=ingestion_report,
        groundability=groundability_report,
        agent=final_agent,
        eval_set=eval_set,
        initial_dev_summary=initial_dev_summary,
        final_dev_summary=final_dev_summary,
        holdout_summary=holdout_summary,
        calibration=calibration,
        iterations=iterations,
        telemetry=client.telemetry,
    )

    console.print(
        f"[bold green]Done![/] Dev: {initial_dev_summary.pass_rate:.1%} -> {final_dev_summary.pass_rate:.1%} | "
        f"Holdout: {holdout_summary.pass_rate:.1%} | Report: {report_path}"
    )
    return report_path


@app.command()
def run(
    brief: Annotated[str, typer.Option("--brief", help="One-paragraph brief describing the desired agent.")],
    docs: Annotated[Path, typer.Option("--docs", help="Folder of reference documents (PDF, TXT, MD, CSV, DOCX).")],
    out: Annotated[Path, typer.Option("--out", help="Output directory for generated agent and evidence.")],
    non_interactive: Annotated[bool, typer.Option("--non-interactive", help="Skip interactive questions and record assumptions.")] = False,
    approve: Annotated[bool, typer.Option("--approve", help="Human checkpoint to approve/edit requirements.")] = False,
    max_questions: Annotated[int, typer.Option("--max-questions", min=0, max=5, help="Max intake clarifying questions.")] = 3,
    max_iterations: Annotated[int, typer.Option("--max-iterations", min=0, max=5, help="Max optimizer iterations.")] = 3,
    tournament: Annotated[bool, typer.Option("--tournament", help="Run 3-candidate prompt tournament before optimizer.")] = False,
) -> None:
    """Run the full ForgeAI agent-building factory end-to-end."""
    run_factory_pipeline(
        brief=brief,
        docs_dir=docs,
        out_dir=out,
        non_interactive=non_interactive,
        approve=approve,
        max_questions=max_questions,
        max_iterations=max_iterations,
        tournament=tournament,
    )


@app.command()
def chat(
    agent: Annotated[Path, typer.Option("--agent", help="Path to produced agent.yaml or agent.json.")],
    query: Annotated[str | None, typer.Option("--query", help="Optional single-turn query (non-interactive).")] = None,
) -> None:
    """Chat with any ForgeAI-generated agent from the CLI."""
    agent_def = load_agent_definition(agent)
    runner = AgentRunner(agent_def)
    console.print(
        f"[bold cyan]Loaded `{agent_def.name}` (v{agent_def.version})[/] | "
        f"Tools: {[t.name for t in agent_def.tools]} | Chunks: {len(runner.chunks)}"
    )

    if query is not None:
        turn = runner.answer(query)
        console.print_json(turn.output.model_dump_json(indent=2))
        return

    console.print("Type your question (or 'exit' to quit).")
    while True:
        user_q = typer.prompt("You")
        if user_q.strip().lower() in {"exit", "quit", ":q"}:
            break
        turn = runner.answer(user_q)
        console.print_json(turn.output.model_dump_json(indent=2))


@app.command("eval")
def eval_cmd(
    agent: Annotated[Path, typer.Option("--agent", help="Path to agent.yaml or agent.json.")],
    evalset: Annotated[Path, typer.Option("--evalset", help="Path to evalset.json.")],
    split: Annotated[str, typer.Option("--split", help="Filter cases: all | dev | holdout.")] = "all",
    out: Annotated[Path | None, typer.Option("--out", help="Optional JSON output path for scorecard.")] = None,
) -> None:
    """Evaluate a produced agent against an evaluation set."""
    cfg = ForgeConfig.from_env()
    set_global_seed(cfg.seed)
    llm = LLMClient.from_config(cfg)
    agent_def = load_agent_definition(agent)
    es = EvalSet.model_validate_json(evalset.read_text(encoding="utf-8"))
    cases = es.cases if split == "all" else [c for c in es.cases if c.split == split]

    runner = AgentRunner(agent_def, llm=llm)
    summary = evaluate_agent_on_cases(runner, cases, llm, split_name=split)

    table = Table(title=f"ForgeAI Eval Summary ({agent_def.name} / {split})")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Cases", f"{summary.passed_cases}/{summary.total_cases}")
    table.add_row("Pass Rate", f"{summary.pass_rate:.1%}")
    table.add_row("Grounding Rate", f"{summary.grounding_rate:.1%}")
    table.add_row("Refusal Accuracy", f"{summary.refusal_accuracy:.1%}")
    table.add_row("Failures", json.dumps(summary.failure_counts))
    console.print(table)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(summary.model_dump_json(indent=2), encoding="utf-8")


@app.command()
def regress(
    agent: Annotated[Path, typer.Option("--agent", help="Path to existing agent.yaml.")],
    docs: Annotated[Path, typer.Option("--docs", help="Path to updated documents folder.")],
    evalset: Annotated[Path, typer.Option("--evalset", help="Path to baseline evalset.json.")],
    out: Annotated[Path, typer.Option("--out", help="Path to write regression_report.md.")],
) -> None:
    """Regression mode: re-evaluate an existing evalset after documents change and report what broke."""
    cfg = ForgeConfig.from_env()
    set_global_seed(cfg.seed)
    llm = LLMClient.from_config(cfg)
    agent_def = load_agent_definition(agent)
    es = EvalSet.model_validate_json(evalset.read_text(encoding="utf-8"))

    baseline_runner = AgentRunner(agent_def, llm=llm)
    before_summary = evaluate_agent_on_cases(baseline_runner, es.cases, llm, split_name="baseline")

    updated_runner = AgentRunner(agent_def, llm=llm, doc_dir_override=docs)
    after_summary = evaluate_agent_on_cases(updated_runner, es.cases, llm, split_name="updated_docs")

    write_regression_report(
        out_path=out,
        agent_name=agent_def.name,
        before_summary=before_summary,
        after_summary=after_summary,
    )
    console.print(
        f"[bold]Regression[/]: {before_summary.pass_rate:.1%} -> {after_summary.pass_rate:.1%} | Report: {out}"
    )


if __name__ == "__main__":
    app()
