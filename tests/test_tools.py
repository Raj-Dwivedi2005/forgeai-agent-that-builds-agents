"""Tests for tool registry, safe calculator, CSV lookup, and brief-specific tool selection."""

from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient, StubBackend
from forgeai.tools.calculator import run_calculator
from forgeai.tools.csv_lookup import run_csv_lookup
from forgeai.tools.registry import ToolRegistry, select_tools_for_agent, validate_tool_attachment


def test_calculator_safe_no_eval() -> None:
    ok = run_calculator("12 * 45 + 30")
    assert ok["ok"] is True
    assert ok["result"] == 570

    bad = run_calculator("__import__('os').system('echo hi')")
    assert bad["ok"] is False


def test_csv_lookup_finds_matching_rows(tmp_path: Path) -> None:
    (tmp_path / "catalogue.csv").write_text(
        "sku,description,unit_price_usd\nSP-90,Turbocharger Bearing Kit,1250\nSP-91,Oil Filter Cartridge,48\n",
        encoding="utf-8",
    )
    res = run_csv_lookup("Turbocharger SP-90", doc_dir=tmp_path)
    assert res["ok"] is True
    assert res["match_count"] == 1
    assert res["matches"][0]["row"]["unit_price_usd"] == "1250"


def test_tool_selection_across_all_four_briefs(tmp_path: Path) -> None:
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)

    # 1. HR brief -> NO tools (no weather, no csv, no current_date)
    hr_dir = tmp_path / "hr"
    hr_dir.mkdir()
    (hr_dir / "leave.md").write_text("Annual leave 24 days.", encoding="utf-8")
    hr_tools = {
        t.name
        for t in select_tools_for_agent(
            "I need an assistant that answers HR policy questions for shore staff covering annual leave, sick leave, and travel meal reimbursements.",
            hr_dir,
            llm=llm,
        )
    }
    assert hr_tools == set()

    # 2. Ship spares brief -> csv_lookup + calculator, NOT current_date (despite "lead times") and NOT weather
    ship_dir = tmp_path / "ship"
    ship_dir.mkdir()
    (ship_dir / "spares.csv").write_text("part_id,unit_price_usd\nNMP-101,420\n", encoding="utf-8")
    ship_tools = {
        t.name
        for t in select_tools_for_agent(
            "I need a ship-spares procurement assistant that looks up spare parts from the spares catalogue CSV, calculates order totals and volume discounts, and checks supplier lead times.",
            ship_dir,
            llm=llm,
        )
    }
    assert ship_tools == {"csv_lookup", "calculator"}

    # 3. Unseen check (Marine Robotics Lab) -> csv_lookup + calculator
    lab_dir = tmp_path / "lab"
    lab_dir.mkdir()
    (lab_dir / "equipment_inventory.csv").write_text("asset_id,daily_rate_usd\nAUV-01,120\n", encoding="utf-8")
    lab_tools = {
        t.name
        for t in select_tools_for_agent(
            "I need a Marine Robotics and AUV Lab assistant that looks up equipment daily rental rates in the inventory CSV and calculates multi-day booking totals.",
            lab_dir,
            llm=llm,
        )
    }
    assert lab_tools == {"csv_lookup", "calculator"}

    # 4. Single PDF Library brief -> NO tools
    lib_dir = tmp_path / "lib"
    lib_dir.mkdir()
    (lib_dir / "library.pdf").write_bytes(b"%PDF-1.4\n")
    lib_tools = {
        t.name
        for t in select_tools_for_agent(
            "I need a public library circulation desk assistant for patrons that answers rules on book borrowing limits, late overdue fines, and room reservation hours.",
            lib_dir,
            llm=llm,
        )
    }
    assert lib_tools == set()


def test_current_date_only_when_brief_asks_for_todays_date(tmp_path: Path) -> None:
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    tools = {
        t.name
        for t in select_tools_for_agent(
            "I need an assistant that checks whether contracts expire relative to today's date using date arithmetic.",
            tmp_path,
            llm=llm,
        )
    }
    assert "current_date" in tools


def test_unjustified_and_irrelevant_tool_rejected(tmp_path: Path) -> None:
    reg = ToolRegistry()
    assert (
        validate_tool_attachment("calculator", "helpful", registry=reg, allowed_candidates={"calculator"})
        is None
    )
    assert (
        validate_tool_attachment(
            "open_meteo_weather",
            "User asked for port weather forecast.",
            registry=reg,
            allowed_candidates={"calculator"},
        )
        is None
    )

    def _bad_llm(_m: str, prompt: str, _j: bool) -> str:
        if "selected_tools" in prompt:
            return '{"selected_tools": [{"name": "open_meteo_weather", "justification": "Maybe staff check weather before commuting."}]}'
        return "{}"

    (tmp_path / "hr.md").write_text("Leave policy.", encoding="utf-8")
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(_bad_llm), "qwen2.5:3b", "llama3.2:3b", use_cache=False)
    tools = select_tools_for_agent("HR policy assistant for shore staff.", tmp_path, llm=llm)
    assert all(t.name != "open_meteo_weather" for t in tools)
