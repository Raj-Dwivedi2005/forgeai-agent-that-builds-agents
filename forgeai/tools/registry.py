"""Tool registry loader, rule-assisted selector, justification validator, and dispatcher."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from forgeai.config import load_prompt
from forgeai.llm import LLMClient
from forgeai.schemas import ToolAttachment
from forgeai.tools.calculator import run_calculator
from forgeai.tools.csv_lookup import run_csv_lookup
from forgeai.tools.current_date import run_current_date
from forgeai.tools.weather import run_open_meteo_weather


class ToolDefinition(BaseModel):
    """Schema for an entry in forgeai/tools/registry.json."""

    name: str
    description: str
    when_to_use: str
    trigger_keywords: list[str] = Field(default_factory=list)
    requires_csv_in_docs: bool = False
    parameters: dict[str, str] = Field(default_factory=dict)


class _ToolChoice(BaseModel):
    name: str
    justification: str


class _ToolSelectionResponse(BaseModel):
    selected_tools: list[_ToolChoice] = Field(default_factory=list)


class ToolRegistry:
    """Loads tool definitions from registry.json."""

    def __init__(self, registry_path: Path | None = None) -> None:
        self.path = registry_path or (Path(__file__).resolve().parent / "registry.json")
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.tools: dict[str, ToolDefinition] = {
            item["name"]: ToolDefinition(**item) for item in raw
        }

    def list_tools(self) -> list[ToolDefinition]:
        return list(self.tools.values())

    def get(self, name: str) -> ToolDefinition | None:
        return self.tools.get(name)


def validate_tool_attachment(
    tool_name: str,
    justification: str,
    *,
    registry: ToolRegistry,
    allowed_candidates: set[str],
) -> ToolAttachment | None:
    """Reject unknown, out-of-candidate, or empty/trivial justifications."""
    if tool_name not in registry.tools or tool_name not in allowed_candidates:
        return None
    clean_just = " ".join(justification.strip().split())
    if len(clean_just) < 12:
        return None
    lower = clean_just.lower()
    if lower in {"useful", "needed", "helpful", "general purpose", "might be useful"}:
        return None
    return ToolAttachment(name=tool_name, justification=clean_just)


def match_candidate_tools(
    brief: str,
    doc_dir: Path,
    registry: ToolRegistry,
    *,
    extra_context: str = "",
) -> dict[str, str]:
    """Deterministically screen registry tools against brief keywords and document inventory."""
    combined = f"{brief}\n{extra_context}".lower()
    has_csv = bool(list(doc_dir.rglob("*.csv"))) if doc_dir.exists() else False
    matched: dict[str, str] = {}

    for name, tool in registry.tools.items():
        if tool.requires_csv_in_docs and not has_csv:
            continue
        hit_kw = ""
        for kw in tool.trigger_keywords:
            if re.search(rf"\b{re.escape(kw.lower())}\b", combined):
                hit_kw = kw
                break
        if name == "csv_lookup" and has_csv and (
            hit_kw or "catalogue" in combined or "parts" in combined or "table" in combined
        ):
            matched[name] = f"csv_present + keyword:{hit_kw or 'csv_data'}"
        elif hit_kw:
            matched[name] = f"keyword:{hit_kw}"
    return matched


def select_tools_for_agent(
    brief: str,
    doc_dir: Path,
    llm: LLMClient | None = None,
    *,
    registry: ToolRegistry | None = None,
    extra_context: str = "",
) -> list[ToolAttachment]:
    """Rule-assisted + LLM-justified tool selection that rejects unjustified or irrelevant tools."""
    reg = registry or ToolRegistry()
    rule_hits = match_candidate_tools(brief, doc_dir, reg, extra_context=extra_context)
    if not rule_hits:
        return []

    candidates_payload = [
        {
            "name": name,
            "description": reg.tools[name].description,
            "when_to_use": reg.tools[name].when_to_use,
            "matched_rule": rule_hits[name],
        }
        for name in rule_hits
    ]

    def _deterministic_fallback() -> _ToolSelectionResponse:
        choices = []
        for name, rule in rule_hits.items():
            choices.append(
                _ToolChoice(
                    name=name,
                    justification=(
                        f"Required by brief ({rule}): {reg.tools[name].description[:90]}"
                    ),
                )
            )
        return _ToolSelectionResponse(selected_tools=choices)

    if llm is None:
        selection = _deterministic_fallback()
    else:
        csv_files = [p.name for p in sorted(doc_dir.rglob("*.csv"))] if doc_dir.exists() else []
        all_files = [p.name for p in sorted(doc_dir.rglob("*")) if p.is_file()] if doc_dir.exists() else []
        prompt = load_prompt("agent_tool_justification_v1.txt").format(
            brief=brief,
            doc_summary=f"Files: {', '.join(all_files[:15])}; CSV files: {', '.join(csv_files) or 'none'}",
            candidate_tools_json=json.dumps(candidates_payload, indent=2),
        )
        selection, _ = llm.complete_structured(
            prompt,
            _ToolSelectionResponse,
            role="generator",
            fallback_fn=_deterministic_fallback,
        )
        # In stub mode or if small LLM omitted a strongly matched CSV/calculator rule, keep rule hits only if justified;
        # Note: if LLM explicitly returned empty for stub, allow deterministic fallback when rule_hits exist.
        if not selection.selected_tools and llm.backend.name == "stub":
            selection = _deterministic_fallback()

    # Ensure strictly matched deterministic calculation/CSV tools aren't silently dropped by small models
    # when the brief explicitly requested CSV lookup or calculations/totals/discounts.
    selected_names = {c.name for c in selection.selected_tools}
    for must_tool in ("csv_lookup", "calculator"):
        if must_tool in rule_hits and must_tool not in selected_names:
            selection.selected_tools.append(
                _ToolChoice(
                    name=must_tool,
                    justification=(
                        f"Required by brief ({rule_hits[must_tool]}): "
                        f"{reg.tools[must_tool].description[:90]}"
                    ),
                )
            )

    validated: list[ToolAttachment] = []
    seen: set[str] = set()
    allowed = set(rule_hits.keys())
    for choice in selection.selected_tools:
        if choice.name in seen:
            continue
        attachment = validate_tool_attachment(
            choice.name,
            choice.justification,
            registry=reg,
            allowed_candidates=allowed,
        )
        if attachment is not None:
            attachment.rule_matched = rule_hits[choice.name]
            validated.append(attachment)
            seen.add(choice.name)
    return validated


def execute_tool(tool_name: str, arguments: dict[str, Any], *, doc_dir: Path) -> dict[str, Any]:
    """Execute one registered tool safely."""
    if tool_name == "calculator":
        return run_calculator(str(arguments.get("expression", "")))
    if tool_name == "csv_lookup":
        return run_csv_lookup(
            str(arguments.get("query", "")),
            doc_dir=doc_dir,
            limit=int(arguments.get("limit", 8)),
        )
    if tool_name == "current_date":
        return run_current_date()
    if tool_name == "open_meteo_weather":
        return run_open_meteo_weather(str(arguments.get("location", "")))
    return {"tool": tool_name, "ok": False, "error": f"Unknown tool: {tool_name}"}
