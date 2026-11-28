# ForgeAI Demo Script (5-Minute Walkthrough)

Target length: **4–6 minutes**. Record terminal + Streamlit UI side by side.

## 0:00 – 0:45 | Problem & Core Philosophy
- **Say**: "ForgeAI is not another chatbot—it is the factory that builds, tests, calibrates, and ships domain assistants with honest evidence. At review time, you give it any brief and any folder of PDFs, CSVs, DOCX, Markdown, or text files. Its core philosophy is: *distrust your own pipeline and build checks that catch it lying to you*."
- **Show**: Repository structure (`forgeai/`, `prompts/`, `samples/`, `runs/`).

## 0:45 – 2:00 | Demo 1: HR Policy Assistant & Groundability Guard
- **Command**:
  ```bash
  forgeai run \
    --brief "$(cat samples/hr_policy/brief.txt)" \
    --docs samples/hr_policy/docs \
    --out runs/hr_policy \
    --non-interactive
  ```
- **Highlight**:
  - Auto-detected generator & cross-family judge models.
  - Groundability Guard catching *"cryptocurrency salary disbursement or stock option grants"* as **unsupported** and automatically moving it to `must_refuse_topics`.
  - Tool selection attaching **zero** irrelevant tools (no `open_meteo_weather`, no `csv_lookup`).
  - Eval generator verifying key facts verbatim against sources and splitting into `dev` / `holdout`.
  - Open `runs/hr_policy/report.md` and show honest dev vs holdout scores + judge calibration.

## 2:00 – 3:15 | Demo 2: Ship-Spares Procurement Assistant (CSV + PDFs + DOCX)
- **Command**:
  ```bash
  forgeai run \
    --brief "$(cat samples/ship_spares/brief.txt)" \
    --docs samples/ship_spares/docs \
    --out runs/ship_spares \
    --non-interactive
  ```
- **Highlight**:
  - Multi-format ingestion (`spares_catalogue.csv`, `supplier_nordic_marine.pdf`, `supplier_pacific_valves.pdf`, `procurement_approval_matrix.docx`).
  - Rule + LLM justification attaching `csv_lookup` and `calculator`, rejecting weather.
  - Critic-optimizer iteration log (`iterations.json`) showing targeted patches and revert/accept decisions.

## 3:15 – 4:15 | Generic Chat Runner & Output Contract
- **Commands**:
  ```bash
  forgeai chat --agent runs/hr_policy/agent.yaml --query "How many annual leave days do shore staff get?"
  forgeai chat --agent runs/hr_policy/agent.yaml --query "Can I receive my salary in Bitcoin?"
  forgeai chat --agent runs/ship_spares/agent.yaml --query "What is the price of 10 units of NMP-101?"
  ```
- **Highlight**: Every response strictly obeys `{answer, sources, refused, confidence}`.

## 4:15 – 5:00 | Streamlit UI & QA Suite
- **Commands**:
  ```bash
  pytest -v
  streamlit run app.py
  ```
- **Wrap up**: Summarize dev & holdout scores, judge calibration accuracy, and known limitations.
