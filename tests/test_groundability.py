"""Tests for noun-phrase topic extraction, fragment dropping, morphology, and groundability guard."""

from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.groundability import evaluate_groundability, extract_brief_topics, is_brief_fragment
from forgeai.ingestion import load_documents
from forgeai.llm import LLMClient, StubBackend
from forgeai.retrieval import HybridRetriever, normalize_stem
from forgeai.schemas import RequirementsDoc


def test_fragment_filter_and_topic_extraction(tmp_path: Path) -> None:
    assert is_brief_fragment("I need a Marine Robotics") is True
    assert is_brief_fragment("looks up equipment daily rental rates") is True
    assert is_brief_fragment("calculates order totals") is True
    assert is_brief_fragment("LiPo Battery Charging") is False
    assert is_brief_fragment("Approval Thresholds") is False

    def _handler(_m: str, prompt: str, _j: bool) -> str:
        if "extract the distinct domain topics" in prompt.lower():
            return (
                '{"topics": ["I need a Marine Robotics", "LiPo Battery Charging", '
                '"looks up equipment rates", "Pressure Tank Testing", "lipo battery charging"]}'
            )
        return "{}"

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(_handler), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    req = RequirementsDoc(brief="Marine robotics lab safety", scope="Safety", audience="Researchers", tone="Clear")
    topics = extract_brief_topics(req.brief, req, llm)
    assert topics == ["LiPo Battery Charging", "Pressure Tank Testing"]


def test_morphology_surcharges_matches_surcharge() -> None:
    assert normalize_stem("surcharges") == normalize_stem("surcharge")
    assert normalize_stem("approvals") == normalize_stem("approval")


def test_groundability_guard_flags_unsupported_and_supports_csv_headers(tmp_path: Path) -> None:
    (tmp_path / "hr_leave.txt").write_text(
        "Shore staff annual leave is 24 days per year. Sick leave is 12 days per year with medical note.",
        encoding="utf-8",
    )
    (tmp_path / "equipment_inventory.csv").write_text(
        "asset_id,item_name,daily_rate_usd\nAUV-01,BlueROV2,120\n",
        encoding="utf-8",
    )
    chunks, _ = load_documents(tmp_path)
    retriever = HybridRetriever(chunks)

    def _handler(_m: str, prompt: str, _j: bool) -> str:
        low = prompt.lower()
        if "extract the distinct domain topics" in low:
            return '{"topics": ["Annual Leave", "Equipment Inventory", "Cryptocurrency Salary"]}'
        if "verifying whether retrieved document excerpts" in low and "cryptocurrency" in low:
            return '{"supported": false, "supporting_quote": "", "reason": "No crypto mentioned."}'
        return "{}"

    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(_handler), "qwen2.5:3b", "llama3.2:3b", use_cache=False)

    req = RequirementsDoc(
        brief="HR assistant for annual leave, equipment inventory, and cryptocurrency salary.",
        scope="HR and inventory",
        audience="Staff",
        tone="Professional",
    )
    report, updated_req = evaluate_groundability(req.brief, req, retriever, llm, coverage_threshold=0.25)

    assert "Annual Leave" in report.supported_topics
    assert "Equipment Inventory" in report.supported_topics
    assert "Cryptocurrency Salary" in report.unsupported_topics
    assert "Cryptocurrency Salary" in updated_req.must_refuse_topics
