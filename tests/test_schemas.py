"""Tests for Pydantic schemas and YAML/JSON agent serialization."""

from pathlib import Path

from forgeai.runner import load_agent_definition, save_agent_definition
from forgeai.schemas import AgentDefinition, AgentOutput, RetrievalConfig, ToolAttachment


def test_agent_definition_yaml_roundtrip(tmp_path: Path) -> None:
    agent = AgentDefinition(
        name="forgeai-hr-test",
        version=1,
        brief="Answer HR policy questions",
        system_prompt="You are an HR policy assistant.",
        grounding_rules=["Cite filenames."],
        refusal_rules=["Refuse missing topics."],
        must_refuse_topics=["crypto payroll"],
        retrieval=RetrievalConfig(chunk_size=500, chunk_overlap=80, top_k=4, hybrid_weight=0.6),
        tools=[ToolAttachment(name="current_date", justification="Need today's date for notice deadlines.", rule_matched="keyword:deadline")],
        doc_dir=str(tmp_path),
    )
    out_file = tmp_path / "agent.yaml"
    save_agent_definition(agent, out_file)
    loaded = load_agent_definition(out_file)
    assert loaded.name == agent.name
    assert loaded.retrieval.top_k == 4
    assert loaded.tools[0].name == "current_date"
    assert loaded.must_refuse_topics == ["crypto payroll"]


def test_agent_output_contract_bounds() -> None:
    out = AgentOutput(answer="24 days", sources=["leave.md"], refused=False, confidence=0.85)
    assert out.refused is False
    assert out.confidence == 0.85
