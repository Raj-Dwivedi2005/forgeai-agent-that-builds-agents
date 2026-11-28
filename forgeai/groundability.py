"""Requirement 2: Groundability guard with noun-phrase topic extraction and quote-verified checks."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from forgeai.config import load_prompt
from forgeai.llm import LLMClient
from forgeai.retrieval import HybridRetriever, normalize_stem, tokenize
from forgeai.schemas import GroundabilityReport, RequirementsDoc, TopicCoverage


class _TopicsExtractionResp(BaseModel):
    topics: list[str] = Field(default_factory=list)


class _TopicVerifyResp(BaseModel):
    supported: bool
    supporting_quote: str = ""
    reason: str = ""


_GENERIC_STOPWORDS = frozenset(
    {
        "need",
        "assistant",
        "answers",
        "answer",
        "questions",
        "question",
        "policy",
        "policies",
        "documents",
        "document",
        "staff",
        "help",
        "support",
        "including",
        "about",
        "also",
        "must",
        "should",
        "using",
        "based",
        "their",
        "information",
        "details",
        "requests",
        "provide",
        "covering",
        "cover",
        "from",
        "with",
        "for",
        "and",
        "the",
        "calculation",
        "calculations",
        "lookup",
        "check",
        "checks",
    }
)

_FRAGMENT_LEAD_VERBS = re.compile(
    r"^(?:i need|an assistant|answers?|looks?\s+up|checks?|calculates?|explains?|provides?|handles?|covers?|helps?)\b",
    re.I,
)


def is_brief_fragment(topic: str) -> bool:
    """Return True if candidate looks like a sentence fragment/verb clause rather than a noun phrase."""
    cleaned = " ".join(topic.strip().split())
    if not cleaned:
        return True
    words = cleaned.split()
    if len(words) < 1 or len(words) > 6:
        return True
    return bool(_FRAGMENT_LEAD_VERBS.match(cleaned))


def _fallback_noun_phrases(brief: str) -> list[str]:
    """Extract clean short noun phrases only if LLM topic extraction fails completely."""
    clauses = re.split(r"[,.;\n]|\band\b|\bor\b|\bplus\b|\bas well as\b", brief, flags=re.I)
    phrases: list[str] = []
    for cl in clauses:
        text = re.sub(
            r"^(?:i need an? .*?(?:that|for)\s+(?:answers?|looks up|checks|calculates|explains)\s+|covering\s+|including\s+)",
            "",
            cl.strip(),
            flags=re.I,
        )
        text = re.sub(r"^(?:looks?\s+up|checks?|calculates?|explains?|answers?)\s+", "", text, flags=re.I)
        words = [w for w in text.strip(" ,:-").split() if w.lower() not in {"the", "our", "from", "in"}]
        if 1 <= len(words) <= 5:
            phrases.append(" ".join(words).title())
    return phrases[:8]


def extract_brief_topics(brief: str, requirements: RequirementsDoc, llm: LLMClient) -> list[str]:
    """Extract short noun-phrase topics via schema-validated LLM call, deduplicate and drop fragments."""
    prompt = load_prompt("groundability_topics_v1.txt").format(brief=brief)
    resp, used_fallback = llm.complete_structured(
        prompt,
        _TopicsExtractionResp,
        role="generator",
        fallback_fn=lambda: _TopicsExtractionResp(topics=_fallback_noun_phrases(brief)),
    )

    raw_topics = list(resp.topics)
    if not raw_topics or (used_fallback is False and all(is_brief_fragment(t) for t in raw_topics)):
        raw_topics = _fallback_noun_phrases(brief)

    # Also allow clean noun phrases already captured in requirements.must_answer_topics
    # only as backup if LLM returned < 2 valid topics.
    if len(raw_topics) < 2:
        raw_topics.extend(requirements.must_answer_topics)

    cleaned_topics: list[str] = []
    seen_norm: set[str] = set()
    for candidate in raw_topics:
        c = " ".join(candidate.strip().split()).strip(" .,:;-")
        if is_brief_fragment(c):
            continue
        norm_tokens = [
            normalize_stem(t)
            for t in tokenize(c)
            if t not in _GENERIC_STOPWORDS and len(t) > 2
        ]
        norm_key = " ".join(sorted(set(norm_tokens)))
        if not norm_key or norm_key in seen_norm:
            continue
        seen_norm.add(norm_key)
        cleaned_topics.append(c)

    if not cleaned_topics:
        return _fallback_noun_phrases(brief)
    return cleaned_topics[:8]


def _quote_exists_in_text(quote: str, text: str) -> bool:
    norm_q = " ".join(re.findall(r"[a-z0-9]+", quote.lower()))
    norm_t = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    if len(norm_q) < 6:
        return False
    return norm_q in norm_t


def evaluate_groundability(
    brief: str,
    requirements: RequirementsDoc,
    retriever: HybridRetriever,
    llm: LLMClient,
    *,
    coverage_threshold: float = 0.25,
) -> tuple[GroundabilityReport, RequirementsDoc]:
    """Retrieve each requested noun-phrase topic against documents + filenames and flag unsupported gaps."""
    topics = extract_brief_topics(brief, requirements, llm)
    coverages: list[TopicCoverage] = []
    supported_topics: list[str] = []
    unsupported_topics: list[str] = []

    corpus_stems = {
        normalize_stem(t)
        for ch in retriever.chunks
        for t in tokenize(f"{ch.source} {ch.text}")
    }

    for topic in topics:
        topic_tokens = [t for t in tokenize(topic) if t not in _GENERIC_STOPWORDS and len(t) > 2]
        if not topic_tokens:
            topic_tokens = [t for t in tokenize(topic) if len(t) > 2]
        topic_stems = [normalize_stem(t) for t in topic_tokens]
        hits = retriever.retrieve(topic, top_k=5)

        if not topic_stems:
            continue

        best_overlap = 0.0
        best_bm25 = 0.0
        best_tfidf = 0.0
        matched_sources: list[str] = []
        matched_excerpts: list[str] = []
        combined_hit_text = ""

        for hit in hits:
            chunk_stems = {normalize_stem(t) for t in tokenize(f"{hit.chunk.source} {hit.chunk.text}")}
            overlap = sum(1 for st in topic_stems if st in chunk_stems) / len(topic_stems)
            best_overlap = max(best_overlap, overlap)
            best_bm25 = max(best_bm25, hit.bm25_score)
            best_tfidf = max(best_tfidf, hit.tfidf_score)
            if hit.chunk.source not in matched_sources:
                matched_sources.append(hit.chunk.source)
            matched_excerpts.append(hit.chunk.text[:180].replace("\n", " "))
            combined_hit_text += f"\n[{hit.chunk.source}]\n{hit.chunk.text}"

        corpus_overlap = sum(1 for st in topic_stems if st in corpus_stems) / len(topic_stems)
        effective_overlap = max(best_overlap, corpus_overlap)
        raw_strength = min(1.0, (best_tfidf * 1.4) + (min(best_bm25, 4.0) / 8.0))
        coverage_score = round(0.65 * effective_overlap + 0.35 * raw_strength, 4)

        if effective_overlap == 0.0 or not hits:
            is_supported = False
            reason = "Unsupported gap (0% topic token match in corpus)."
        elif effective_overlap >= 0.70 and coverage_score >= coverage_threshold:
            is_supported = True
            reason = (
                f"Supported deterministically (coverage={coverage_score:.2f}, "
                f"overlap={effective_overlap:.2f}, tfidf={best_tfidf:.2f})."
            )
        else:
            # Ambiguous middle band (partial lexical match or paraphrased term):
            # ask LLM verifier requiring a verbatim quote present in the retrieved chunks.
            excerpts_block = "\n\n---\n\n".join(
                f"[{h.chunk.source}]\n{h.chunk.text[:550]}" for h in hits[:4]
            )
            verify_prompt = load_prompt("groundability_verify_v1.txt").format(
                topic=topic,
                excerpts_block=excerpts_block,
            )
            verdict, used_fb = llm.complete_structured(
                verify_prompt,
                _TopicVerifyResp,
                role="generator",
                fallback_fn=lambda ov=effective_overlap, cs=coverage_score: _TopicVerifyResp(
                    supported=ov >= 0.60 and cs >= coverage_threshold,
                    supporting_quote="",
                    reason="Deterministic fallback threshold.",
                ),
            )
            quote_ok = _quote_exists_in_text(verdict.supporting_quote, combined_hit_text)
            if not used_fb and verdict.supported and quote_ok:
                is_supported = True
                reason = (
                    f"Supported (quote-verified: \"{verdict.supporting_quote[:80]}\"; "
                    f"coverage={coverage_score:.2f}, overlap={effective_overlap:.2f})."
                )
            else:
                is_supported = False
                why = (
                    verdict.reason
                    if not used_fb and not verdict.supported
                    else "No verbatim supporting quote verified in retrieved excerpts."
                )
                reason = (
                    f"Unsupported gap ({why} coverage={coverage_score:.2f}, "
                    f"overlap={effective_overlap:.2f})."
                )

        if is_supported:
            supported_topics.append(topic)
        else:
            unsupported_topics.append(topic)

        coverages.append(
            TopicCoverage(
                topic=topic,
                best_score=coverage_score,
                matched_sources=matched_sources[:3] if is_supported else [],
                matched_excerpts=matched_excerpts[:2] if is_supported else [],
                supported=is_supported,
                reason=reason,
            )
        )

    report = GroundabilityReport(
        coverage_threshold=coverage_threshold,
        topics=coverages,
        supported_topics=supported_topics,
        unsupported_topics=unsupported_topics,
    )

    updated = requirements.model_copy(deep=True)
    updated.unsupported_topics = unsupported_topics
    updated.must_answer_topics = supported_topics or requirements.must_answer_topics
    existing_refuse = {r.lower(): r for r in updated.must_refuse_topics}
    for gap in unsupported_topics:
        if gap.lower() not in existing_refuse:
            updated.must_refuse_topics.append(gap)

    return report, updated
