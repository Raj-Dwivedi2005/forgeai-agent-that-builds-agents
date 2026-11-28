"""Pydantic schemas for every ForgeAI pipeline artifact and runtime contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ClarifyingQA(BaseModel):
    """Single clarifying question and answer pair from intake."""

    question: str
    answer: str


class RequirementsDoc(BaseModel):
    """Structured requirements produced by the intake interviewer and groundability guard."""

    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    unsupported_topics: list[str] = Field(default_factory=list)
    clarifying_qa: list[ClarifyingQA] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    interactive_mode: bool = False
    human_approved: bool = False


class DocumentChunk(BaseModel):
    """Indexed document chunk with source metadata."""

    chunk_id: str
    source: str
    file_type: str
    chunk_index: int
    text: str
    char_start: int = 0
    char_end: int = 0


class RetrievedChunk(BaseModel):
    """Retrieved chunk paired with hybrid, BM25, and TF-IDF scores."""

    chunk: DocumentChunk
    score: float
    bm25_score: float = 0.0
    tfidf_score: float = 0.0


class IngestionFileStatus(BaseModel):
    """Per-file ingestion telemetry."""

    filename: str
    file_type: str
    status: Literal["ok", "empty", "warning", "error"]
    chunks_created: int = 0
    characters: int = 0
    message: str = ""


class IngestionReport(BaseModel):
    """Summary of document ingestion across a folder."""

    doc_dir: str
    total_files: int
    loaded_files: int
    total_chunks: int
    files: list[IngestionFileStatus] = Field(default_factory=list)


class TopicCoverage(BaseModel):
    """Groundability score for a single requested topic."""

    topic: str
    best_score: float
    matched_sources: list[str] = Field(default_factory=list)
    matched_excerpts: list[str] = Field(default_factory=list)
    supported: bool
    reason: str


class GroundabilityReport(BaseModel):
    """Overall groundability guard output."""

    coverage_threshold: float
    topics: list[TopicCoverage] = Field(default_factory=list)
    supported_topics: list[str] = Field(default_factory=list)
    unsupported_topics: list[str] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    """Tunable retrieval hyperparameters."""

    chunk_size: int = Field(default=600, ge=200, le=2000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    top_k: int = Field(default=4, ge=1, le=12)
    hybrid_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    refusal_gate_min_score: float = Field(default=0.08, ge=0.0, le=1.0)


class ToolAttachment(BaseModel):
    """A tool attached to an agent with mandatory justification."""

    name: str
    justification: str
    rule_matched: str = ""


class OutputContractSchema(BaseModel):
    """Declarative description of the agent's JSON output contract."""

    type: str = "object"
    required_fields: list[str] = Field(
        default_factory=lambda: ["answer", "sources", "refused", "confidence"]
    )
    properties: dict[str, str] = Field(
        default_factory=lambda: {
            "answer": "string - concise grounded answer or polite refusal",
            "sources": "array[string] - cited filenames or tool names used",
            "refused": "boolean - true when refusing unsupported or out-of-scope query",
            "confidence": "number [0.0, 1.0] - calibrated confidence score",
        }
    )


class AgentOutput(BaseModel):
    """Runtime output contract returned by every generated agent."""

    answer: str
    sources: list[str] = Field(default_factory=list)
    refused: bool = False
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class AgentDefinition(BaseModel):
    """Complete declarative definition of a generated agent (saved as agent.yaml)."""

    name: str
    version: int = 1
    brief: str
    system_prompt: str
    grounding_rules: list[str] = Field(default_factory=list)
    refusal_rules: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: list[ToolAttachment] = Field(default_factory=list)
    output_contract: OutputContractSchema = Field(default_factory=OutputContractSchema)
    doc_dir: str = ""
    generator_model: str = ""
    judge_model: str = ""
    tournament_winner_id: str | None = None
    tournament_scores: dict[str, float] = Field(default_factory=dict)


EvalCategory = Literal["answerable", "out_of_scope", "edge_ambiguous", "edge_multi_doc"]


class EvalCase(BaseModel):
    """Single generated evaluation case with verified source grounding."""

    id: str
    category: EvalCategory
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_key_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    split: Literal["dev", "holdout"] = "dev"
    verified_grounding: bool = False
    verification_note: str = ""


class EvalFunnelStats(BaseModel):
    """Additive accounting funnel from generated candidates to admitted eval cases."""

    total_generated: int = 0
    failed_verification: int = 0
    oos_dropped_answered_by_docs: int = 0
    duplicates_removed: int = 0
    capped_after_quota: int = 0
    admitted: int = 0
    generation_rounds: int = 0


class EvalSet(BaseModel):
    """Full generated evaluation dataset with dev/holdout split and exact funnel stats."""

    seed: int = 42
    total_generated: int = 0
    dropped_unverified: int = 0
    funnel: EvalFunnelStats = Field(default_factory=EvalFunnelStats)
    cases: list[EvalCase] = Field(default_factory=list)
    quota_shortfalls: dict[str, int] = Field(
        default_factory=dict,
        description="Per-type counts still below minimum after all generation rounds (0 = quota met).",
    )


FailureType = Literal["none", "retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]


class DeterministicChecks(BaseModel):
    """Deterministic per-case verification results computed before calling LLM judge."""

    refusal_correct: bool
    source_matched: bool
    expected_source_in_retrieved: bool
    key_fact_coverage: float = Field(ge=0.0, le=1.0)
    matched_facts: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    numbers_grounded: bool
    ungrounded_numbers: list[str] = Field(default_factory=list)
    conclusive: bool = False


class JudgeScore(BaseModel):
    """Per-case evaluation verdict combining deterministic checks and LLM judge."""

    case_id: str
    category: EvalCategory
    split: Literal["dev", "holdout"]
    question: str
    agent_output: AgentOutput
    retrieved_sources: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    gate_triggered: bool = False
    gate_reason: str = ""
    grounded: bool
    correct: bool
    refused_correctly: bool
    passed: bool
    failure_type: FailureType = "none"
    deterministic: DeterministicChecks
    used_llm_judge: bool = False
    llm_raw_verdict: dict[str, Any] | None = None
    contradiction_detected: bool = False
    reasked_on_contradiction: bool = False
    rationale: str = ""


class GateStats(BaseModel):
    """Before/after deterministic refusal gate impact on a split."""

    gated_cases: int = 0
    refusal_accuracy_before_gate: float = 1.0
    refusal_accuracy_after_gate: float = 1.0


class EvalSummary(BaseModel):
    """Aggregated scorecard across a split or full eval set."""

    split: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    grounding_rate: float
    refusal_accuracy: float
    refusal_pass: int = 0
    refusal_total: int = 0
    answerable_accuracy: float
    gate_stats: GateStats = Field(default_factory=GateStats)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    scores: list[JudgeScore] = Field(default_factory=list)


class CalibrationSampleResult(BaseModel):
    """Result of one planted calibration check."""

    sample_id: str
    sample_type: str
    expected_pass: bool
    predicted_pass: bool
    correct_judgment: bool
    note: str = ""


class CalibrationTypeStats(BaseModel):
    """Per-category calibration breakdown."""

    sample_type: str
    total: int
    correct: int
    accuracy: float


class CalibrationResult(BaseModel):
    """Judge calibration metrics on planted known-good and known-bad answers."""

    total_samples: int
    correct_judgments: int
    accuracy: float
    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int
    per_type: list[CalibrationTypeStats] = Field(default_factory=list)
    samples: list[CalibrationSampleResult] = Field(default_factory=list)


class IterationLog(BaseModel):
    """Audit trail entry for one critic-optimizer iteration."""

    iteration: int
    target_failure_type: str
    patch_id: str = ""
    targeted_case_ids: list[str] = Field(default_factory=list)
    patch_description: str
    changes: dict[str, Any] = Field(default_factory=dict)
    dev_score_before: float
    dev_score_after: float
    accepted: bool
    reason: str


class LLMTelemetry(BaseModel):
    """Token, latency, cache, and fallback telemetry for a run."""

    provider: str
    generator_model: str
    judge_model: str
    same_model_family_warning: bool = False
    total_calls: int = 0
    cache_hits: int = 0
    json_repairs: int = 0
    deterministic_fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    elapsed_sec: float = 0.0
    budget_stopped_early: bool = False
    budget_stop_reason: str = ""
