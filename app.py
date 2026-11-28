"""Streamlit UI for ForgeAI: Agent Factory + Generic Chat Runner."""

from __future__ import annotations

import json
import os
from pathlib import Path

import streamlit as st

from forgeai.cli import run_factory_pipeline
from forgeai.config import ForgeConfig, get_project_root
from forgeai.runner import AgentRunner, load_agent_definition

st.set_page_config(page_title="ForgeAI — The Agent That Builds Agents", page_icon="⚒️", layout="wide")

st.title("⚒️ ForgeAI — The Agent That Builds Agents")
st.caption(
    "Autonomous agent factory: intake → groundability guard → declarative agent generation → "
    "verified evals → calibrated judge → critic-optimizer loop → honest report."
)

root = get_project_root()
runs_root = root / "runs"
runs_root.mkdir(parents=True, exist_ok=True)

with st.sidebar:
    st.header("LLM Configuration")
    provider = st.selectbox("Provider", ["auto", "ollama", "openai_compat", "stub"], index=0)
    gen_model = st.text_input("Generator Model", value=os.getenv("FORGEAI_GENERATOR_MODEL", "qwen2.5:3b"))
    judge_model = st.text_input("Judge Model (different family)", value=os.getenv("FORGEAI_JUDGE_MODEL", "llama3.2:3b"))
    base_url = st.text_input("OpenAI-Compat Base URL (optional)", value=os.getenv("OPENAI_BASE_URL", ""))
    api_key = st.text_input("API Key (optional, never saved)", type="password", value="")

tab_factory, tab_chat, tab_artifacts = st.tabs(["🏭 Build Agent (Factory)", "💬 Chat Runner", "📊 Run Reports"])

with tab_factory:
    st.subheader("Create & Optimize a New Agent")
    col1, col2 = st.columns([2, 1])
    with col1:
        brief = st.text_area(
            "One-paragraph brief",
            value="I need an assistant that answers HR policy questions for shore staff covering leave, travel expenses, remote work, and cryptocurrency salary options.",
            height=110,
        )
        default_docs = str(root / "samples" / "hr_policy" / "docs")
        docs_dir_str = st.text_input("Documents folder path", value=default_docs)
    with col2:
        run_name = st.text_input("Run output name", value="streamlit_demo")
        max_iters = st.slider("Max optimizer iterations", min_value=0, max_value=3, value=3)
        use_tournament = st.checkbox("Run 3-prompt tournament", value=False)

    if st.button("🚀 Run ForgeAI Factory", type="primary"):
        docs_path = Path(docs_dir_str)
        out_path = runs_root / run_name
        if not docs_path.exists():
            st.error(f"Documents folder not found: {docs_path}")
        else:
            cfg = ForgeConfig.from_env()
            cfg.provider = provider
            cfg.generator_model = gen_model
            cfg.judge_model = judge_model
            cfg.compat_generator_model = gen_model
            cfg.compat_judge_model = judge_model
            if base_url:
                cfg.openai_base_url = base_url.rstrip("/")
            if api_key:
                cfg.openai_api_key = api_key

            with st.spinner("Running intake, groundability guard, evalgen, judge, and critic-optimizer..."):
                try:
                    report_path = run_factory_pipeline(
                        brief=brief,
                        docs_dir=docs_path,
                        out_dir=out_path,
                        non_interactive=True,
                        max_iterations=max_iters,
                        tournament=use_tournament,
                        config=cfg,
                    )
                    st.success(f"Factory finished! Report saved to `{report_path}`")
                    st.markdown(report_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    st.error(f"Factory run failed: {exc}")

with tab_chat:
    st.subheader("Test Any Generated Agent")
    agent_files = sorted(runs_root.glob("**/agent.yaml"))
    if not agent_files:
        st.info("No generated agents found under `runs/*/agent.yaml` yet. Build one in the Factory tab or via CLI.")
    else:
        selected = st.selectbox("Select agent.yaml", [str(p) for p in agent_files])
        agent_def = load_agent_definition(Path(selected))
        with st.expander("Agent Definition & Output Contract", expanded=False):
            st.write(f"**Name**: `{agent_def.name}` (v{agent_def.version})")
            st.write(f"**Tools**: {[t.name for t in agent_def.tools]}")
            st.write(f"**Must Refuse**: {agent_def.must_refuse_topics}")
            st.code(agent_def.system_prompt)

        question = st.text_input("Ask the agent a question:")
        if st.button("Send Question") and question.strip():
            cfg = ForgeConfig.from_env()
            cfg.provider = provider
            if base_url:
                cfg.openai_base_url = base_url.rstrip("/")
            if api_key:
                cfg.openai_api_key = api_key
            from forgeai.llm import LLMClient

            llm = LLMClient.from_config(cfg)
            runner = AgentRunner(agent_def, llm=llm)
            turn = runner.answer(question)
            st.json(turn.output.model_dump(mode="json"))
            if turn.retrieved:
                with st.expander("Retrieved Context Chunks"):
                    for r in turn.retrieved:
                        st.markdown(f"**{r.chunk.source}** (score={r.score}): {r.chunk.text[:300]}...")

with tab_artifacts:
    st.subheader("Committed & Local Run Evidence")
    reports = sorted(runs_root.glob("**/report.md"))
    if not reports:
        st.info("No reports found yet.")
    else:
        chosen_report = st.selectbox("Select run report", [str(p) for p in reports])
        rp = Path(chosen_report)
        sc = rp.parent / "scorecard.json"
        if sc.exists():
            data = json.loads(sc.read_text(encoding="utf-8"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Dev Final", f"{data['dev_final']['pass_rate']:.1%}")
            c2.metric("Holdout", f"{data['holdout']['pass_rate']:.1%}")
            c3.metric("Grounding", f"{data['holdout']['grounding_rate']:.1%}")
            c4.metric("Judge Cal.", f"{data['judge_calibration']['accuracy']:.1%}")
        st.markdown(rp.read_text(encoding="utf-8"))
