"""Tests for critic-optimizer non-repeating patch ladders and revert logic."""

from pathlib import Path

from forgeai.config import ForgeConfig
from forgeai.llm import LLMClient, StubBackend
from forgeai.optimizer import optimize_agent
from forgeai.schemas import AgentDefinition, EvalCase, RetrievalConfig


def test_optimizer_never_repeats_patches_and_reverts_non_improving(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "policy.txt").write_text(
        "Shore staff receive 24 days of annual leave per year.", encoding="utf-8"
    )
    cfg = ForgeConfig(provider="stub", cache_dir=tmp_path / "cache")
    llm = LLMClient(cfg, StubBackend(), "qwen2.5:3b", "llama3.2:3b", use_cache=False)

    agent = AgentDefinition(
        name="test-agent",
        version=1,
        brief="HR policy",
        system_prompt="Answer HR questions.",
        retrieval=RetrievalConfig(chunk_size=400, chunk_overlap=50, top_k=2, hybrid_weight=0.5),
        doc_dir=str(docs_dir),
    )
    dev_cases = [
        EvalCase(
            id="d1",
            category="answerable",
            question="What is the secret unlisted bonus?",
            expected_sources=["missing.txt"],
            expected_key_facts=["USD 9999"],
            should_refuse=False,
            split="dev",
            verified_grounding=True,
        )
    ]
    final_agent, final_summary, logs = optimize_agent(
        agent, dev_cases, llm, out_dir=tmp_path / "out", max_iterations=3, use_llm_judge=False
    )
    assert len(logs) == 3
    patch_ids = [log.patch_id for log in logs]
    assert len(patch_ids) == len(set(patch_ids))  # Strictly non-repeating patches
    assert all(not log.accepted for log in logs)
    assert final_agent.version == 1
    assert final_summary.pass_rate == 0.0
