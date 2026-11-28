"""Requirement 3: Declarative agent generator with tool selection and optional prompt tournament."""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.config import load_prompt
from forgeai.llm import LLMClient
from forgeai.schemas import (
    AgentDefinition,
    IngestionReport,
    OutputContractSchema,
    RequirementsDoc,
    RetrievalConfig,
    ToolAttachment,
)
from forgeai.tools.registry import select_tools_for_agent


class _SystemPromptDraft(BaseModel):
    system_prompt: str
    grounding_rules: list[str] = Field(default_factory=list)
    refusal_rules: list[str] = Field(default_factory=list)


PROMPT_TOURNAMENT_VARIANTS: dict[str, str] = {
    "strict_citation": (
        "Emphasize ultra-strict verbatim citation of source filenames and numbers; forbid inference."
    ),
    "balanced_helpful": (
        "Emphasize clear, well-structured answers for the target audience while refusing any unsupported gap."
    ),
    "refusal_first": (
        "Check refusal boundaries and evidence sufficiency first before drafting any factual statement."
    ),
}


def _slugify_agent_name(brief: str) -> str:
    words = re.findall(r"[a-z0-9]+", brief.lower())
    filtered = [w for w in words if w not in {"i", "need", "an", "a", "the", "that", "for", "assistant"}]
    slug = "-".join(filtered[:5]) or "domain-assistant"
    return f"forgeai-{slug}"


def generate_prompt_variant(
    requirements: RequirementsDoc,
    tools: list[ToolAttachment],
    ingestion_report: IngestionReport,
    llm: LLMClient,
    *,
    variant_id: str = "strict_citation",
) -> _SystemPromptDraft:
    """Generate one candidate system prompt + rules using prompts/agent_system_prompt_v1.txt."""
    variant_instruction = PROMPT_TOURNAMENT_VARIANTS.get(
        variant_id, PROMPT_TOURNAMENT_VARIANTS["strict_citation"]
    )
    tools_summary = (
        "\n".join(f"- {t.name}: {t.justification}" for t in tools)
        if tools
        else "(No external tools attached; answer strictly from retrieved documents.)"
    )
    sources_summary = ", ".join(
        f.filename for f in ingestion_report.files if f.status == "ok"
    ) or "(none)"

    def _fallback() -> _SystemPromptDraft:
        return _SystemPromptDraft(
            system_prompt=(
                f"You are an assistant whose scope is: {requirements.scope} "
                f"Target audience: {requirements.audience}. Tone: {requirements.tone}. "
                "Answer ONLY using facts from the retrieved documents or attached tools. "
                "Cite exact source filenames. Refuse clearly when evidence is missing."
            ),
            grounding_rules=[
                "Only state facts, numbers, dates, and identifiers explicitly present in retrieved context or tool output.",
                "Cite exact source filenames in the 'sources' field.",
                "Never extrapolate across missing policy clauses or undocumented specifications.",
            ],
            refusal_rules=[
                "Set refused=true and sources=[] if the topic is in must_refuse_topics.",
                "Set refused=true if retrieved documents lack sufficient evidence to answer.",
            ],
        )

    prompt = load_prompt("agent_system_prompt_v1.txt").format(
        variant_instruction=variant_instruction,
        scope=requirements.scope,
        audience=requirements.audience,
        tone=requirements.tone,
        must_answer_topics=", ".join(requirements.must_answer_topics) or "(general doc topics)",
        must_refuse_topics=", ".join(requirements.must_refuse_topics) or "(unsupported queries)",
        tools_summary=tools_summary,
        sources_summary=sources_summary,
    )
    draft, _ = llm.complete_structured(
        prompt,
        _SystemPromptDraft,
        role="generator",
        fallback_fn=_fallback,
    )
    return draft


def generate_agent(
    requirements: RequirementsDoc,
    doc_dir: Path,
    ingestion_report: IngestionReport,
    llm: LLMClient,
    *,
    variant_id: str = "strict_citation",
    retrieval_config: RetrievalConfig | None = None,
) -> AgentDefinition:
    """Produce a complete declarative AgentDefinition from requirements + documents."""
    extra_ctx = f"{requirements.scope} {' '.join(requirements.must_answer_topics)}"
    tools = select_tools_for_agent(
        requirements.brief,
        doc_dir,
        llm,
        extra_context=extra_ctx,
    )
    draft = generate_prompt_variant(
        requirements,
        tools,
        ingestion_report,
        llm,
        variant_id=variant_id,
    )

    return AgentDefinition(
        name=_slugify_agent_name(requirements.brief),
        version=1,
        brief=requirements.brief,
        system_prompt=draft.system_prompt,
        grounding_rules=draft.grounding_rules,
        refusal_rules=draft.refusal_rules,
        must_refuse_topics=list(requirements.must_refuse_topics),
        retrieval=retrieval_config or RetrievalConfig(),
        tools=tools,
        output_contract=OutputContractSchema(),
        doc_dir=str(doc_dir.resolve()),
        generator_model=llm.generator_model,
        judge_model=llm.judge_model,
        tournament_winner_id=variant_id,
    )
