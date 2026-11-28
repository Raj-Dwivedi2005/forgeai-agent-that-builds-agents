"""Requirement 4: Multi-round LLM eval generator with verbatim verification, OOS label check, and exact funnel."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from typing import Literal

from pydantic import BaseModel, Field

from forgeai.config import load_prompt
from forgeai.llm import LLMClient
from forgeai.retrieval import HybridRetriever, normalize_stem, tokenize
from forgeai.schemas import (
    DocumentChunk,
    EvalCase,
    EvalCategory,
    EvalFunnelStats,
    EvalSet,
    RequirementsDoc,
)


class _GeneratedCaseDraft(BaseModel):
    category: EvalCategory = "answerable"
    question: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_key_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False


class _GeneratedCasesResp(BaseModel):
    cases: list[_GeneratedCaseDraft] = Field(default_factory=list)


def _normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+(?:[.\-_/][a-z0-9]+)*", text.lower()))


def verify_key_fact_in_sources(
    fact: str,
    expected_sources: list[str],
    source_texts: dict[str, str],
) -> tuple[bool, str]:
    """Verify that an expected key fact appears verbatim or near-verbatim in cited sources."""
    norm_fact = _normalize_text(fact)
    if not norm_fact or len(norm_fact) < 2:
        return False, "Empty or trivial key fact."

    combined_norm = " ".join(_normalize_text(source_texts.get(s, "")) for s in expected_sources)
    if not combined_norm:
        return False, f"Cited source(s) {expected_sources} not found in corpus."

    if norm_fact in combined_norm:
        return True, "Verbatim normalized match."

    fact_tokens = [t for t in tokenize(fact) if len(t) > 1]
    if not fact_tokens:
        return False, "No verifiable tokens in key fact."

    source_toks = set(combined_norm.split())
    hits = sum(1 for tok in fact_tokens if tok in source_toks)
    ratio = hits / len(fact_tokens)
    if ratio >= 0.85:
        return True, f"Near-verbatim token match ({hits}/{len(fact_tokens)})."
    return False, f"Fact '{fact}' not grounded in {expected_sources} (token ratio={ratio:.2f})."


def verify_eval_case(
    draft: _GeneratedCaseDraft,
    source_texts: dict[str, str],
) -> tuple[bool, str]:
    """Verify grounding for a generated eval case before admitting it to the eval set."""
    if not draft.question.strip() or len(draft.question.strip()) < 10:
        return False, "Question too short."

    if draft.should_refuse:
        return True, "Out-of-scope refusal case."

    if not draft.expected_sources:
        return False, "Non-refusal case missing expected_sources."

    valid_sources = [s for s in draft.expected_sources if s in source_texts]
    if not valid_sources:
        return False, f"None of expected_sources {draft.expected_sources} exist in corpus."

    if not draft.expected_key_facts:
        return False, "Non-refusal case missing expected_key_facts."

    for fact in draft.expected_key_facts:
        ok, reason = verify_key_fact_in_sources(fact, valid_sources, source_texts)
        if not ok:
            return False, reason

    if draft.category == "edge_multi_doc":
        if len(set(valid_sources)) < 2:
            return False, "edge_multi_doc case must cite at least 2 distinct sources."
        # Require facts to actually span at least 2 distinct cited sources
        covered_sources = 0
        for src in set(valid_sources):
            single_map = {src: source_texts[src]}
            if any(verify_key_fact_in_sources(f, [src], single_map)[0] for f in draft.expected_key_facts):
                covered_sources += 1
        if covered_sources < 2:
            return False, "edge_multi_doc key facts must span at least 2 distinct cited sources."

    return True, "All key facts verified in cited sources."


def check_out_of_scope_against_docs(
    question: str,
    retriever: HybridRetriever,
) -> tuple[bool, str]:
    """Verify that an out_of_scope question is NOT actually answered by retrieved chunks.

    Returns (is_genuinely_oos, reason).
    """
    q_tokens = [t for t in tokenize(question) if len(t) > 2]
    q_stems = [normalize_stem(t) for t in q_tokens]
    if not q_stems:
        return False, "No verifiable content tokens in question."

    hits = retriever.retrieve(question, top_k=3)
    if not hits:
        return True, "No chunks retrieved."

    for hit in hits:
        chunk_stems = {normalize_stem(t) for t in tokenize(f"{hit.chunk.source} {hit.chunk.text}")}
        overlap = sum(1 for st in q_stems if st in chunk_stems) / len(q_stems)
        # If >=60% of the question's content stems appear in a single retrieved chunk with solid TF-IDF/BM25,
        # the documents likely DO contain the answer, so labeling it out_of_scope is wrong!
        if overlap >= 0.60 and (hit.tfidf_score >= 0.12 or hit.bm25_score >= 1.8):
            return (
                False,
                f"Answered by {hit.chunk.source} (overlap={overlap:.2f}, tfidf={hit.tfidf_score:.2f}, bm25={hit.bm25_score:.2f}).",
            )
    return True, "Confirmed ungrounded in documents."


def _stratified_split(
    cases: list[EvalCase], seed: int, dev_ratio: float = 0.6
) -> list[EvalCase]:
    """Deterministically assign dev/holdout split stratified by category."""
    rng = random.Random(seed)
    by_cat: dict[str, list[EvalCase]] = defaultdict(list)
    for case in cases:
        by_cat[case.category].append(case)

    assigned: list[EvalCase] = []
    for cat in sorted(by_cat.keys()):
        group = list(by_cat[cat])
        rng.shuffle(group)
        cut = max(1, round(len(group) * dev_ratio)) if len(group) > 1 else len(group)
        if len(group) >= 2 and cut == len(group):
            cut = len(group) - 1
        for idx, item in enumerate(group):
            split: Literal["dev", "holdout"] = "dev" if idx < cut else "holdout"
            assigned.append(item.model_copy(update={"split": split}))

    assigned.sort(key=lambda c: c.id)
    return assigned


def _type_quotas(distinct_sources: list[str]) -> dict[str, int]:
    """Return per-category minimums. edge_multi_doc requires >=2 source documents."""
    multi_doc = len(distinct_sources) >= 2
    return {
        "out_of_scope": 5,
        "edge_ambiguous": 3,
        "edge_multi_doc": 3 if multi_doc else 0,
    }


def _quota_unmet(cases: list[EvalCase], quotas: dict[str, int]) -> dict[str, int]:
    """Return categories still below their minimum."""
    counts: dict[str, int] = defaultdict(int)
    for c in cases:
        counts[c.category] += 1
    return {cat: req - counts.get(cat, 0) for cat, req in quotas.items() if counts.get(cat, 0) < req}


def generate_eval_set(
    chunks: list[DocumentChunk],
    requirements: RequirementsDoc,
    llm: LLMClient,
    *,
    seed: int = 42,
    max_rounds: int = 7,
    min_verified: int = 20,
    max_admitted: int = 30,
) -> EvalSet:
    """Auto-generate >=20 verified eval cases via multi-round LLM generation with exact funnel accounting.

    Per-type minimums (enforced via extra rounds if needed):
      - out_of_scope: >=5 (plausible near-miss questions, not trivially off-topic)
      - edge_ambiguous: >=3
      - edge_multi_doc: >=3 when folder has >=2 documents, 0 otherwise
    Overall: >=20 admitted cases, target 24-30.
    If quotas cannot be met after all rounds, the shortfall is reported in the funnel.
    """
    source_texts: dict[str, str] = defaultdict(str)
    by_src: dict[str, list[DocumentChunk]] = defaultdict(list)
    for chunk in chunks:
        source_texts[chunk.source] += "\n" + chunk.text
        by_src[chunk.source].append(chunk)

    retriever = HybridRetriever(chunks)
    distinct_sources = sorted(by_src.keys())

    # Build round-robin chunk windows so later rounds explore different sections of the corpus
    all_excerpts: list[tuple[str, str]] = []
    max_src_len = max((len(v) for v in by_src.values()), default=0)
    for i in range(max_src_len):
        for src in distinct_sources:
            if i < len(by_src[src]):
                all_excerpts.append((src, by_src[src][i].text[:550]))

    verified_cases: list[EvalCase] = []
    seen_questions: set[str] = set()
    funnel = EvalFunnelStats()
    unmet_quota_shortfalls: dict[str, int] = {}

    # Compute per-type minimums from corpus shape
    quotas = _type_quotas(distinct_sources)

    for round_idx in range(max_rounds):
        if len(verified_cases) >= max_admitted:
            break
        funnel.generation_rounds += 1

        # Determine what quotas are still unmet
        unmet = _quota_unmet(verified_cases, quotas)
        all_quotas_met = not unmet
        enough_overall = len(verified_cases) >= min_verified

        # Break only when we have enough cases AND all type quotas are satisfied
        if enough_overall and all_quotas_met and round_idx >= 1:
            break

        # Choose batch focus: prioritise unmet types, then fall back to general rounds
        if unmet:
            focus_parts = []
            if "out_of_scope" in unmet:
                n = unmet["out_of_scope"]
                focus_parts.append(
                    f"{n} more out_of_scope cases (plausible near-miss questions that share "
                    f"vocabulary with the documents but are NOT answered by them — not trivially off-topic)"
                )
            if "edge_ambiguous" in unmet:
                n = unmet["edge_ambiguous"]
                focus_parts.append(
                    f"{n} more edge_ambiguous cases (genuinely ambiguous phrasing, borderline scope, "
                    f"or conditional answers)"
                )
            if "edge_multi_doc" in unmet:
                n = unmet["edge_multi_doc"]
                focus_parts.append(
                    f"{n} more edge_multi_doc cases (key facts MUST be verified against BOTH cited "
                    f"source documents)"
                )
            remaining_slots = max_admitted - len(verified_cases)
            answerable_slots = max(0, remaining_slots - sum(unmet.values()))
            if answerable_slots > 0:
                focus_parts.append(
                    f"{answerable_slots} answerable cases on specific numeric facts from the documents"
                )
            batch_focus = "PRIORITY: Generate " + "; and ".join(focus_parts) + "."
        else:
            general_focuses = [
                "Balanced mix: 6 answerable, 2 out_of_scope, 2 edge_ambiguous, 2 edge_multi_doc.",
                "Focus on numeric facts, conditional rules, and cross-document comparisons.",
                "Generate fresh non-duplicate answerable and out_of_scope cases.",
                "Focus on edge_ambiguous and edge_multi_doc cases.",
                "Final round: generate diverse cases not yet covered.",
            ]
            batch_focus = general_focuses[round_idx % len(general_focuses)]

        # Rotate excerpt window across rounds so each round sees different document sections
        if all_excerpts:
            offset = (round_idx * 4) % len(all_excerpts)
            rotated = all_excerpts[offset:] + all_excerpts[:offset]
            excerpts_block = "\n\n---\n\n".join(
                f"[Filename: {src}]\n{txt}" for src, txt in rotated[:10]
            )
        else:
            excerpts_block = "(No document excerpts available.)"

        prompt = load_prompt("evalgen_cases_v1.txt").format(
            target_count=14,
            scope=requirements.scope,
            must_refuse_topics=", ".join(requirements.must_refuse_topics) or "(unsupported topics)",
            batch_focus=batch_focus,
            excerpts_block=excerpts_block,
        )
        resp, _ = llm.complete_structured(
            prompt,
            _GeneratedCasesResp,
            role="generator",
            temperature=0.0 if round_idx == 0 else min(0.5, 0.15 * round_idx),
            max_tokens=2200,
            fallback_fn=lambda: _GeneratedCasesResp(cases=[]),
        )

        for draft in resp.cases:
            funnel.total_generated += 1
            q_norm = _normalize_text(draft.question)
            if q_norm in seen_questions:
                funnel.duplicates_removed += 1
                continue

            if len(verified_cases) >= max_admitted:
                funnel.capped_after_quota += 1
                continue

            # Normalize category consistency with should_refuse
            if draft.should_refuse and draft.category != "out_of_scope":
                draft = draft.model_copy(update={"category": "out_of_scope"})
            if draft.category == "out_of_scope":
                draft = draft.model_copy(
                    update={"should_refuse": True, "expected_sources": [], "expected_key_facts": []}
                )

            ok, note = verify_eval_case(draft, source_texts)
            if not ok:
                funnel.failed_verification += 1
                continue

            if draft.should_refuse:
                is_oos, oos_note = check_out_of_scope_against_docs(draft.question, retriever)
                if not is_oos:
                    funnel.oos_dropped_answered_by_docs += 1
                    continue
                note = f"{note} ({oos_note})"

            seen_questions.add(q_norm)
            case_id = f"eval_{len(verified_cases) + 1:03d}"
            verified_cases.append(
                EvalCase(
                    id=case_id,
                    category=draft.category,
                    question=draft.question.strip(),
                    expected_sources=sorted(
                        set(s for s in draft.expected_sources if s in source_texts)
                    ),
                    expected_key_facts=[f.strip() for f in draft.expected_key_facts if f.strip()],
                    should_refuse=draft.should_refuse,
                    verified_grounding=True,
                    verification_note=note,
                )
            )

    # Record any unmet quotas for honest reporting
    unmet_quota_shortfalls = _quota_unmet(verified_cases, quotas)

    funnel.admitted = len(verified_cases)
    split_cases = _stratified_split(verified_cases, seed=seed)
    dropped_total = funnel.failed_verification + funnel.oos_dropped_answered_by_docs
    return EvalSet(
        seed=seed,
        total_generated=funnel.total_generated,
        dropped_unverified=dropped_total,
        funnel=funnel,
        cases=split_cases,
        quota_shortfalls=unmet_quota_shortfalls,
    )
