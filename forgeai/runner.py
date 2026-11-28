"""Generic runtime chat runner with deterministic refusal gate and output contract."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from forgeai.config import ForgeConfig, load_prompt
from forgeai.ingestion import load_documents
from forgeai.llm import LLMClient
from forgeai.retrieval import HybridRetriever, normalize_stem, tokenize
from forgeai.schemas import AgentDefinition, AgentOutput, RetrievedChunk
from forgeai.tools.registry import execute_tool


@dataclass
class RunTurnResult:
    """Full trace of one query through an AgentRunner."""

    output: AgentOutput
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = field(default_factory=list)
    used_fallback: bool = False
    gate_triggered: bool = False
    gate_reason: str = ""


def load_agent_definition(agent_path: Path) -> AgentDefinition:
    """Load an AgentDefinition from YAML or JSON."""
    raw = agent_path.read_text(encoding="utf-8")
    if agent_path.suffix.lower() == ".json":
        return AgentDefinition.model_validate_json(raw)
    data = yaml.safe_load(raw)
    return AgentDefinition.model_validate(data)


def save_agent_definition(agent: AgentDefinition, agent_path: Path) -> None:
    """Save an AgentDefinition to YAML or JSON."""
    agent_path.parent.mkdir(parents=True, exist_ok=True)
    payload = agent.model_dump(mode="json")
    if agent_path.suffix.lower() == ".json":
        agent_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        agent_path.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def _extract_math_expression(question: str, tool_outputs: list[dict[str, Any]]) -> str | None:
    """Extract an explicit arithmetic expression or quantity*unit_price computation if asked."""
    explicit = re.findall(r"(\d+(?:\.\d+)?(?:\s*[+\-*/]\s*\d+(?:\.\d+)?)+)", question)
    if explicit:
        return explicit[0].strip()

    qty_match = re.search(
        r"\b(\d+)\s*(?:units?|pcs?|pieces?|items?|spares?|days?)\b", question, re.I
    )
    if qty_match and tool_outputs:
        qty = qty_match.group(1)
        for out in tool_outputs:
            if out.get("tool") == "csv_lookup" and out.get("ok") and out.get("matches"):
                row = out["matches"][0].get("row", {})
                for key, val in row.items():
                    if any(w in key.lower() for w in ("price", "cost", "rate", "usd", "inr", "eur")):
                        num = re.search(r"\d+(?:\.\d+)?", str(val).replace(",", ""))
                        if num:
                            return f"{qty} * {num.group(0)}"
    return None


def _extract_weather_location(question: str) -> str | None:
    match = re.search(
        r"\b(?:weather|forecast|temperature|wind)\s+(?:in|at|for)\s+([A-Za-z][A-Za-z\s\-]{1,35})",
        question,
        re.I,
    )
    if match:
        return match.group(1).strip(" ?.,")
    return None


class AgentRunner:
    """Loads any declarative AgentDefinition, retrieves docs, runs allowed tools, and enforces refusal gate."""

    def __init__(
        self,
        agent: AgentDefinition,
        llm: LLMClient | None = None,
        *,
        doc_dir_override: Path | None = None,
    ) -> None:
        self.agent = agent
        self.doc_dir = doc_dir_override or Path(agent.doc_dir)
        self.llm = llm or LLMClient.from_config(ForgeConfig.from_env())
        self.chunks, self.ingestion_report = load_documents(
            self.doc_dir,
            chunk_size=agent.retrieval.chunk_size,
            chunk_overlap=agent.retrieval.chunk_overlap,
        )
        self.retriever = HybridRetriever(
            self.chunks,
            hybrid_weight=agent.retrieval.hybrid_weight,
        )
        self.allowed_tools = {t.name for t in agent.tools}

    def rebuild_retriever(self) -> None:
        """Rebuild chunks and retriever after optimizer updates retrieval hyperparameters."""
        self.chunks, self.ingestion_report = load_documents(
            self.doc_dir,
            chunk_size=self.agent.retrieval.chunk_size,
            chunk_overlap=self.agent.retrieval.chunk_overlap,
        )
        self.retriever = HybridRetriever(
            self.chunks,
            hybrid_weight=self.agent.retrieval.hybrid_weight,
        )

    def _matches_must_refuse(self, question: str) -> str | None:
        q_stems = {normalize_stem(t) for t in tokenize(question) if len(t) > 2}
        q_lower = question.lower()
        for topic in self.agent.must_refuse_topics:
            topic_lower = topic.lower().strip()
            if not topic_lower:
                continue
            if topic_lower in q_lower:
                return topic
            t_stems = [normalize_stem(t) for t in tokenize(topic_lower) if len(t) > 2]
            if len(t_stems) >= 2:
                overlap = sum(1 for st in t_stems if st in q_stems)
                if overlap / len(t_stems) >= 0.67:
                    return topic
            elif len(t_stems) == 1 and t_stems[0] in q_stems:
                return topic
        return None

    def _retrieval_confidence(self, question: str, retrieved: list[RetrievedChunk]) -> float:
        """Compute raw un-normalized retrieval confidence [0, 1] combining TF-IDF, BM25, and stem overlap."""
        if not retrieved:
            return 0.0
        q_stems = [normalize_stem(t) for t in tokenize(question) if len(t) > 2]
        if not q_stems:
            return 0.0
        best_conf = 0.0
        for item in retrieved[:3]:
            chunk_stems = {
                normalize_stem(t) for t in tokenize(f"{item.chunk.source} {item.chunk.text}")
            }
            overlap = sum(1 for st in q_stems if st in chunk_stems) / len(q_stems)
            raw_lex = min(1.0, item.tfidf_score * 1.4 + min(item.bm25_score, 4.0) / 8.0)
            conf = 0.6 * overlap + 0.4 * raw_lex
            best_conf = max(best_conf, conf)
        return round(best_conf, 4)

    def _evaluate_refusal_gate(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        tool_outputs: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        """Deterministic refusal gate before invoking LLM answer generation."""
        refused_topic = self._matches_must_refuse(question)
        if refused_topic:
            # Verify whether the refused topic's own stems have strong corpus support in top chunks
            t_stems = [normalize_stem(t) for t in tokenize(refused_topic) if len(t) > 2]
            top_stems = {
                normalize_stem(t)
                for item in retrieved[:2]
                for t in tokenize(f"{item.chunk.source} {item.chunk.text}")
            }
            topic_support = (
                sum(1 for st in t_stems if st in top_stems) / len(t_stems) if t_stems else 0.0
            )
            if topic_support < 0.75:
                return (
                    True,
                    f"Gate: matched must_refuse topic '{refused_topic}' (top-chunk support={topic_support:.2f}).",
                )

        if not retrieved and not tool_outputs:
            return True, "Gate: zero retrieved chunks and no tool outputs."

        has_useful_tool = any(t.get("ok") for t in tool_outputs)
        ret_conf = self._retrieval_confidence(question, retrieved)
        min_thresh = max(0.18, self.agent.retrieval.refusal_gate_min_score)
        if ret_conf < min_thresh and not has_useful_tool:
            return (
                True,
                f"Gate: retrieval confidence {ret_conf:.2f} below threshold {min_thresh:.2f} and no tool output.",
            )
        return False, ""

    def _run_relevant_tools(self, question: str) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []
        q_lower = question.lower()

        if "csv_lookup" in self.allowed_tools:
            res = execute_tool("csv_lookup", {"query": question, "limit": 6}, doc_dir=self.doc_dir)
            if res.get("ok") and res.get("match_count", 0) > 0:
                outputs.append(res)

        if "current_date" in self.allowed_tools and any(
            w in q_lower for w in ("today", "current date", "what date", "date arithmetic", "days until")
        ):
            outputs.append(execute_tool("current_date", {}, doc_dir=self.doc_dir))

        if "open_meteo_weather" in self.allowed_tools:
            loc = _extract_weather_location(question)
            if loc:
                outputs.append(
                    execute_tool("open_meteo_weather", {"location": loc}, doc_dir=self.doc_dir)
                )

        if "calculator" in self.allowed_tools:
            expr = _extract_math_expression(question, outputs)
            if expr:
                outputs.append(execute_tool("calculator", {"expression": expr}, doc_dir=self.doc_dir))

        return outputs

    def answer(self, question: str, *, enable_refusal_gate: bool = True) -> RunTurnResult:
        """Answer a user question returning an AgentOutput conforming to the output contract."""
        retrieved = self.retriever.retrieve(question, top_k=self.agent.retrieval.top_k)
        tool_outputs = self._run_relevant_tools(question)

        gate_triggered = False
        gate_reason = ""
        if enable_refusal_gate:
            gate_triggered, gate_reason = self._evaluate_refusal_gate(
                question, retrieved, tool_outputs
            )
            if gate_triggered:
                return RunTurnResult(
                    output=AgentOutput(
                        answer=(
                            "I cannot answer this request because it falls outside the supported "
                            "document scope."
                        ),
                        sources=[],
                        refused=True,
                        confidence=0.92,
                    ),
                    retrieved=retrieved,
                    tool_outputs=tool_outputs,
                    used_fallback=False,
                    gate_triggered=True,
                    gate_reason=gate_reason,
                )

        if retrieved:
            context_lines = []
            for item in retrieved:
                context_lines.append(
                    f"[Source: {item.chunk.source} | chunk={item.chunk.chunk_index} | score={item.score}]\n"
                    f"{item.chunk.text}"
                )
            context_block = "\n\n---\n\n".join(context_lines)
        else:
            context_block = "(No relevant chunks retrieved.)"

        tool_block = (
            json.dumps(tool_outputs, indent=2, ensure_ascii=False)
            if tool_outputs
            else "(No tools triggered.)"
        )

        prompt = load_prompt("runner_answer_v1.txt").format(
            system_prompt=self.agent.system_prompt,
            grounding_rules="\n".join(f"- {r}" for r in self.agent.grounding_rules) or "- Cite exact sources.",
            refusal_rules="\n".join(f"- {r}" for r in self.agent.refusal_rules) or "- Refuse when unsupported.",
            must_refuse_topics=", ".join(self.agent.must_refuse_topics) or "(none)",
            context_block=context_block,
            tool_block=tool_block,
            question=question,
        )

        def _deterministic_answer() -> AgentOutput:
            if not retrieved and not tool_outputs:
                return AgentOutput(
                    answer="I cannot answer this because no supporting document evidence was retrieved.",
                    sources=[],
                    refused=True,
                    confidence=0.85,
                )
            sources = sorted({r.chunk.source for r in retrieved[:2]})
            for t in tool_outputs:
                if t.get("ok") and t.get("tool"):
                    sources.append(str(t["tool"]))
            snippet = retrieved[0].chunk.text[:350] if retrieved else json.dumps(tool_outputs[0])
            return AgentOutput(
                answer=f"Based on the available documents: {snippet}",
                sources=sources,
                refused=False,
                confidence=0.65,
            )

        output, used_fallback = self.llm.complete_structured(
            prompt,
            AgentOutput,
            role="generator",
            fallback_fn=_deterministic_answer,
        )

        valid_sources = {r.chunk.source for r in retrieved} | {
            str(t.get("tool")) for t in tool_outputs if t.get("ok")
        }
        if output.refused:
            output.sources = []
        else:
            cleaned_sources = [s for s in output.sources if s in valid_sources]
            if not cleaned_sources and retrieved:
                cleaned_sources = [retrieved[0].chunk.source]
            output.sources = cleaned_sources

        return RunTurnResult(
            output=output,
            retrieved=retrieved,
            tool_outputs=tool_outputs,
            used_fallback=used_fallback,
            gate_triggered=gate_triggered,
            gate_reason=gate_reason,
        )
