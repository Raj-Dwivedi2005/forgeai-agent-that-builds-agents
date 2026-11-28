"""Requirement 1: Intake interviewer (interactive dialogue + non-interactive mode + human approval)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.config import load_prompt
from forgeai.llm import LLMClient
from forgeai.schemas import ClarifyingQA, DocumentChunk, IngestionReport, RequirementsDoc


class _ClarifyingQuestionsResp(BaseModel):
    questions: list[str] = Field(default_factory=list)


class _RequirementsDraftResp(BaseModel):
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


def summarize_documents_for_prompt(
    chunks: list[DocumentChunk], report: IngestionReport, max_chars: int = 2400
) -> str:
    """Create a compact summary of loaded files and leading excerpts for intake/generator prompts."""
    lines: list[str] = []
    for f in report.files:
        lines.append(f"- {f.filename} ({f.file_type}, status={f.status}, chunks={f.chunks_created})")

    seen_sources: set[str] = set()
    excerpt_budget = max_chars
    excerpts: list[str] = []
    for chunk in chunks:
        if chunk.source in seen_sources:
            continue
        seen_sources.add(chunk.source)
        snippet = chunk.text[:320].replace("\n", " ")
        entry = f"[{chunk.source}] {snippet}"
        if excerpt_budget - len(entry) < 0:
            break
        excerpts.append(entry)
        excerpt_budget -= len(entry)

    return "Files:\n" + ("\n".join(lines) or "(none)") + "\n\nSample Excerpts:\n" + (
        "\n".join(excerpts) or "(none)"
    )


def _deterministic_topics_from_brief(brief: str) -> list[str]:
    parts = re.split(r"[,;.]|\band\b|\bincluding\b|\bsuch as\b", brief, flags=re.I)
    topics: list[str] = []
    for p in parts:
        cleaned = " ".join(p.strip().split())
        if 3 <= len(cleaned.split()) <= 10:
            topics.append(cleaned)
    return topics[:6] or [brief[:80].strip()]


def run_intake(
    brief: str,
    chunks: list[DocumentChunk],
    ingestion_report: IngestionReport,
    llm: LLMClient,
    *,
    non_interactive: bool = True,
    max_questions: int = 3,
    input_fn: Callable[[str], str] = input,
    approve: bool = False,
) -> RequirementsDoc:
    """Run the intake interviewer to produce a structured RequirementsDoc."""
    doc_summary = summarize_documents_for_prompt(chunks, ingestion_report)
    qa_pairs: list[ClarifyingQA] = []

    if not non_interactive and max_questions > 0:
        q_prompt = load_prompt("intake_questions_v1.txt").format(
            max_questions=max_questions,
            brief=brief,
            doc_summary=doc_summary,
        )
        q_resp, _ = llm.complete_structured(
            q_prompt,
            _ClarifyingQuestionsResp,
            role="generator",
            fallback_fn=lambda: _ClarifyingQuestionsResp(
                questions=[
                    "Who is the primary target audience for this assistant?",
                    "What tone should the assistant use (e.g., concise formal policy style)?",
                    "Are there topics the assistant must explicitly refuse even if partially asked?",
                ][:max_questions]
            ),
        )
        for q in q_resp.questions[:max_questions]:
            ans = input_fn(f"[ForgeAI Intake] {q}\n> ").strip()
            if ans:
                qa_pairs.append(ClarifyingQA(question=q, answer=ans))

    qa_block = (
        "\n".join(f"Q: {item.question}\nA: {item.answer}" for item in qa_pairs)
        if qa_pairs
        else "(Non-interactive mode: no user dialogue conducted.)"
    )
    mode_note = (
        "Interactive session completed."
        if not non_interactive
        else "Non-interactive unattended run: record explicit assumptions for audience, tone, and refusal scope."
    )

    def _fallback_req() -> _RequirementsDraftResp:
        return _RequirementsDraftResp(
            scope=f"Answer user questions grounded in provided documents for: {brief.strip()}",
            audience="Staff / end users referenced in the brief",
            tone="Clear, factual, concise, and polite",
            must_answer_topics=_deterministic_topics_from_brief(brief),
            must_refuse_topics=[
                "Requests lacking supporting evidence in the provided documents",
                "Speculative advice or external unverified claims",
            ],
            assumptions=[
                "Answers must strictly cite provided documents or attached tools.",
                "Unverified or out-of-scope requests must be refused rather than guessed.",
            ],
        )

    req_prompt = load_prompt("intake_requirements_v1.txt").format(
        brief=brief,
        doc_summary=doc_summary,
        qa_block=qa_block,
        mode_note=mode_note,
    )
    draft, _ = llm.complete_structured(
        req_prompt,
        _RequirementsDraftResp,
        role="generator",
        fallback_fn=_fallback_req,
    )

    assumptions = list(draft.assumptions)
    if non_interactive and not assumptions:
        assumptions = [
            "Non-interactive mode: assumed factual, concise tone and strict refusal for unsupported topics."
        ]

    req = RequirementsDoc(
        brief=brief.strip(),
        scope=draft.scope.strip(),
        audience=draft.audience.strip(),
        tone=draft.tone.strip(),
        must_answer_topics=[t.strip() for t in draft.must_answer_topics if t.strip()],
        must_refuse_topics=[t.strip() for t in draft.must_refuse_topics if t.strip()],
        clarifying_qa=qa_pairs,
        assumptions=assumptions,
        interactive_mode=not non_interactive,
        human_approved=not approve,
    )

    if approve and not non_interactive:
        print("\n--- Proposed Requirements ---")
        print(json.dumps(req.model_dump(mode="json"), indent=2))
        decision = input_fn("Approve requirements? [y]es / [e]dit JSON file path / [a]bort: ").strip().lower()
        if decision.startswith("a"):
            raise RuntimeError("Aborted by human checkpoint before agent generation.")
        if decision.startswith("e"):
            edited_path = Path(input_fn("Enter path to edited requirements JSON: ").strip())
            req = RequirementsDoc.model_validate_json(edited_path.read_text(encoding="utf-8"))
        req.human_approved = True

    return req
