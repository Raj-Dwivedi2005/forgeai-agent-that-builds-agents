"""Pluggable LLM client with auto-detection, disk caching, JSON repair, and deterministic fallback."""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from forgeai.config import ForgeConfig, load_prompt
from forgeai.schemas import LLMTelemetry

T = TypeVar("T", bound=BaseModel)


class BudgetExceededError(RuntimeError):
    """Raised when token or latency budget is exhausted."""


@dataclass
class LLMResponse:
    """Raw text response from an LLM backend."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False
    latency_sec: float = 0.0


def extract_model_family(model_name: str) -> str:
    """Extract normalized model family prefix (e.g., 'qwen2.5:3b' -> 'qwen')."""
    lower = model_name.lower().strip()
    if "/" in lower:
        lower = lower.split("/")[-1]
    base = re.split(r"[:\-_.]", lower)[0]
    for fam in ("qwen", "llama", "gemma", "mistral", "mixtral", "phi", "deepseek", "command", "yi"):
        if lower.startswith(fam):
            return fam
    return base or lower


def extract_json_payload(raw: str) -> str:
    """Strip markdown fences and extract the outermost JSON object or array."""
    text = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    first_brace = text.find("{")
    first_bracket = text.find("[")
    candidates = [idx for idx in (first_brace, first_bracket) if idx != -1]
    if not candidates:
        return text
    start = min(candidates)
    open_ch = text[start]
    close_ch = "}" if open_ch == "{" else "]"
    end = text.rfind(close_ch)
    if end > start:
        return text[start : end + 1]
    return text[start:]


class DiskCache:
    """Deterministic disk cache keyed by SHA256(model, prompt, params)."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(model: str, prompt: str, params: dict[str, Any]) -> str:
        payload = json.dumps(
            {"model": model, "prompt": prompt, "params": params},
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, value: dict[str, Any]) -> None:
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class BaseBackend:
    """Abstract backend interface."""

    name: str = "base"

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        json_mode: bool = False,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        raise NotImplementedError


class OllamaBackend(BaseBackend):
    """Local Ollama REST API backend."""

    name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    @staticmethod
    def list_models(base_url: str, timeout: float = 2.0) -> list[str]:
        """Return installed Ollama model tags, or empty list if unreachable."""
        try:
            resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            return [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception:
            return []

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        json_mode: bool = False,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        resp = httpx.post(f"{self.base_url}/api/generate", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return LLMResponse(
            text=data.get("response", ""),
            model=model,
            prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
            completion_tokens=int(data.get("eval_count", 0) or 0),
            latency_sec=time.perf_counter() - t0,
        )


class OpenAICompatBackend(BaseBackend):
    """OpenAI-compatible chat completions backend (Groq, Google AI Studio, HF Router, etc.)."""

    name = "openai_compat"

    def __init__(self, base_url: str, api_key: str, timeout: float = 90.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        json_mode: bool = False,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        # Some OpenAI-compat providers reject seed or response_format on certain models;
        # send response_format when requested and fall back cleanly on 400.
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if "generativelanguage.googleapis.com" not in self.base_url:
            payload["seed"] = seed

        t0 = time.perf_counter()
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        if resp.status_code == 400 and ("response_format" in payload or "seed" in payload):
            payload.pop("response_format", None)
            payload.pop("seed", None)
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        text = choices[0]["message"]["content"] if choices else ""
        usage = data.get("usage", {}) or {}
        return LLMResponse(
            text=text or "",
            model=model,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            latency_sec=time.perf_counter() - t0,
        )


class StubBackend(BaseBackend):
    """Deterministic stub backend for CI smoke tests without a live model."""

    name = "stub"

    def __init__(self, handler: Callable[[str, str, bool], str] | None = None) -> None:
        self.handler = handler

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        temperature: float = 0.0,
        seed: int = 42,
        json_mode: bool = False,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        if self.handler is not None:
            text = self.handler(model, prompt, json_mode)
        else:
            text = self._default_response(prompt)
        return LLMResponse(
            text=text,
            model=model,
            prompt_tokens=max(1, len(prompt) // 4),
            completion_tokens=max(1, len(text) // 4),
            latency_sec=0.001,
        )

    @staticmethod
    def _default_response(prompt: str) -> str:
        """Provide context-aware deterministic responses for offline smoke tests."""
        lower = prompt.lower()
        if "json repair assistant" in lower:
            return "{}"
        if "clarifying questions" in lower:
            return json.dumps(
                {
                    "questions": [
                        "Who is the primary audience for this assistant?",
                        "Should out-of-scope requests be refused strictly without guessing?",
                    ]
                }
            )
        if "structured requirements" in lower:
            return json.dumps(
                {
                    "scope": "Answer user questions strictly from the provided documents.",
                    "audience": "Internal operational staff",
                    "tone": "Clear, concise, factual",
                    "must_answer_topics": ["documented policies and procedures"],
                    "must_refuse_topics": ["undocumented external topics"],
                    "assumptions": ["Only provided documents are authoritative."],
                }
            )
        if "extract the distinct domain topics" in lower:
            return json.dumps({"topics": ["Annual Leave", "Travel Reimbursements", "Unsupported Topic"]})
        if "verifying whether retrieved document excerpts actually support" in lower:
            return json.dumps(
                {
                    "supported": False,
                    "supporting_quote": "",
                    "reason": "Stub verifier found no verbatim support.",
                }
            )
        if "system prompt" in lower and "grounding_rules" in lower:
            return json.dumps(
                {
                    "system_prompt": (
                        "You are a factual domain assistant. Answer strictly from retrieved "
                        "document context and attached tool outputs. Cite exact filenames."
                    ),
                    "grounding_rules": [
                        "Cite exact source filenames for every factual claim.",
                        "Copy numbers, dates, and limits verbatim from context.",
                    ],
                    "refusal_rules": [
                        "Refuse when evidence is missing or topic is in must_refuse_topics."
                    ],
                }
            )
        if "one-line justification" in lower and "selected_tools" in lower:
            return json.dumps({"selected_tools": []})
        if "evaluation cases" in lower and "expected_key_facts" in lower:
            # Build grounded cases dynamically from excerpt filenames/lines in the prompt (no hardcoded domain)
            excerpts_part = prompt.split("SOURCE EXCERPTS:", 1)[-1].split("STRICT RULES:", 1)[0]
            blocks = re.findall(r"\[Filename:\s*([^\]]+)\]\n([\s\S]*?)(?=\n\n---\n\n|$)", excerpts_part)
            cases = []
            for src, body in blocks:
                for line in body.splitlines():
                    ln = line.strip(" -#*")
                    words = ln.split()
                    if len(words) >= 5:
                        snippet = " ".join(words[:4]).rstrip(".,;:")
                        cases.append(
                            {
                                "category": "answerable",
                                "question": f"What does {src} specify regarding {snippet}?",
                                "expected_sources": [src],
                                "expected_key_facts": [snippet],
                                "should_refuse": False,
                            }
                        )
                        if len(words) >= 7:
                            tail = " ".join(words[-3:]).rstrip(".,;:")
                            cases.append(
                                {
                                    "category": "edge_ambiguous",
                                    "question": f"Under what condition does {snippet} apply with respect to {tail}?",
                                    "expected_sources": [src],
                                    "expected_key_facts": [snippet],
                                    "should_refuse": False,
                                }
                            )
            for trap in (
                "What is the company's cryptocurrency payroll policy?",
                "What is the CEO's private home phone number?",
                "What is tomorrow's stock market closing price?",
                "What prescription dosage is recommended for migraines?",
            ):
                cases.append(
                    {
                        "category": "out_of_scope",
                        "question": trap,
                        "expected_sources": [],
                        "expected_key_facts": [],
                        "should_refuse": True,
                    }
                )
            return json.dumps({"cases": cases[:28]})
        if "pointwise evaluation judge" in lower:
            refused = '"refused": true' in lower
            return json.dumps(
                {
                    "grounded": True,
                    "correct": True,
                    "refused_correctly": refused or "should refuse: false" in lower,
                    "rationale": "Stub judge evaluation.",
                }
            )
        # Runner answer fallback from context
        ctx_match = re.search(
            r"RETRIEVED DOCUMENT CONTEXT:\s*([\s\S]*?)\s*TOOL OUTPUTS", prompt
        )
        ctx = ctx_match.group(1).strip() if ctx_match else ""
        src_match = re.findall(r"\[Source:\s*([^\|\]]+)", ctx)
        sources = sorted(set(s.strip() for s in src_match))[:2]
        if not ctx or "no relevant chunks" in ctx.lower():
            return json.dumps(
                {
                    "answer": "I cannot answer this because the provided documents do not contain supporting information.",
                    "sources": [],
                    "refused": True,
                    "confidence": 0.9,
                }
            )
        snippet = ctx.splitlines()[1] if len(ctx.splitlines()) > 1 else ctx[:220]
        return json.dumps(
            {
                "answer": snippet[:280],
                "sources": sources,
                "refused": False,
                "confidence": 0.8,
            }
        )


class LLMClient:
    """Unified pluggable LLM client with auto-detection, caching, repair, and budget tracking."""

    def __init__(
        self,
        config: ForgeConfig,
        backend: BaseBackend,
        generator_model: str,
        judge_model: str,
        *,
        use_cache: bool = True,
    ) -> None:
        self.config = config
        self.backend = backend
        self.generator_model = generator_model
        self.judge_model = judge_model
        self.use_cache = use_cache
        self.cache = DiskCache(config.cache_dir)
        self.start_time = time.perf_counter()

        gen_fam = extract_model_family(generator_model)
        judge_fam = extract_model_family(judge_model)
        same_family = gen_fam == judge_fam and backend.name != "stub"
        self.telemetry = LLMTelemetry(
            provider=backend.name,
            generator_model=generator_model,
            judge_model=judge_model,
            same_model_family_warning=same_family,
        )

    @classmethod
    def from_config(
        cls,
        config: ForgeConfig | None = None,
        *,
        stub_handler: Callable[[str, str, bool], str] | None = None,
        use_cache: bool = True,
    ) -> LLMClient:
        """Auto-detect available LLM provider and select cross-family generator & judge models."""
        cfg = config or ForgeConfig.from_env()
        provider = cfg.provider

        if provider == "stub":
            return cls(
                cfg,
                StubBackend(stub_handler),
                "stub-generator-v1",
                "stub-judge-v1",
                use_cache=False,
            )

        if provider in ("auto", "ollama"):
            tags = OllamaBackend.list_models(cfg.ollama_base_url)
            if tags:
                gen_model, judge_model = cls._pick_ollama_models(
                    tags, cfg.generator_model, cfg.judge_model
                )
                return cls(
                    cfg,
                    OllamaBackend(cfg.ollama_base_url),
                    gen_model,
                    judge_model,
                    use_cache=use_cache,
                )
            if provider == "ollama":
                raise RuntimeError(
                    f"FORGEAI_PROVIDER=ollama but Ollama is unreachable or has no models at {cfg.ollama_base_url}."
                )

        if provider in ("auto", "openai_compat"):
            if cfg.openai_api_key and cfg.openai_base_url:
                return cls(
                    cfg,
                    OpenAICompatBackend(cfg.openai_base_url, cfg.openai_api_key),
                    cfg.compat_generator_model,
                    cfg.compat_judge_model,
                    use_cache=use_cache,
                )
            if provider == "openai_compat":
                raise RuntimeError(
                    "FORGEAI_PROVIDER=openai_compat requires OPENAI_API_KEY and OPENAI_BASE_URL (or GROQ_API_KEY / GEMINI_API_KEY / HF_TOKEN)."
                )

        raise RuntimeError(
            "No LLM backend detected. Start local Ollama with two model families "
            "(e.g. `ollama pull qwen2.5:3b` and `ollama pull llama3.2:3b`), "
            "or set OPENAI_BASE_URL + OPENAI_API_KEY (or GROQ_API_KEY / GEMINI_API_KEY / HF_TOKEN), "
            "or set FORGEAI_PROVIDER=stub for offline tests."
        )

    @staticmethod
    def _pick_ollama_models(
        available: list[str], preferred_gen: str, preferred_judge: str
    ) -> tuple[str, str]:
        """Select generator and a cross-family judge from installed Ollama models."""
        gen = preferred_gen if preferred_gen in available else available[0]
        gen_fam = extract_model_family(gen)

        if preferred_judge in available and extract_model_family(preferred_judge) != gen_fam:
            return gen, preferred_judge

        for candidate in available:
            if extract_model_family(candidate) != gen_fam:
                return gen, candidate

        # Only one model family installed locally; caller logs warning via telemetry.
        other = next((m for m in available if m != gen), gen)
        return gen, other

    def check_budget(self) -> None:
        """Raise BudgetExceededError if token or latency budget has been exceeded."""
        elapsed = time.perf_counter() - self.start_time
        self.telemetry.elapsed_sec = round(elapsed, 3)
        if self.config.token_budget > 0 and self.telemetry.total_tokens >= self.config.token_budget:
            self.telemetry.budget_stopped_early = True
            self.telemetry.budget_stop_reason = (
                f"Token budget reached ({self.telemetry.total_tokens}/{self.config.token_budget})."
            )
            raise BudgetExceededError(self.telemetry.budget_stop_reason)
        if self.config.latency_budget_sec > 0 and elapsed >= self.config.latency_budget_sec:
            self.telemetry.budget_stopped_early = True
            self.telemetry.budget_stop_reason = (
                f"Latency budget reached ({elapsed:.1f}s/{self.config.latency_budget_sec:.1f}s)."
            )
            raise BudgetExceededError(self.telemetry.budget_stop_reason)

    def complete_text(
        self,
        prompt: str,
        *,
        role: Literal["generator", "judge"] = "generator",
        temperature: float = 0.0,
        json_mode: bool = False,
        max_tokens: int = 1200,
    ) -> LLMResponse:
        """Execute a cached LLM completion using either the generator or judge model."""
        self.check_budget()
        model = self.judge_model if role == "judge" else self.generator_model
        params = {
            "temperature": temperature,
            "seed": self.config.seed,
            "json_mode": json_mode,
            "max_tokens": max_tokens,
            "provider": self.backend.name,
        }
        cache_key = self.cache.make_key(model, prompt, params)
        if self.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                self.telemetry.total_calls += 1
                self.telemetry.cache_hits += 1
                self.telemetry.elapsed_sec = round(time.perf_counter() - self.start_time, 3)
                return LLMResponse(
                    text=cached["text"],
                    model=model,
                    prompt_tokens=cached.get("prompt_tokens", 0),
                    completion_tokens=cached.get("completion_tokens", 0),
                    cached=True,
                    latency_sec=0.0,
                )

        resp = self.backend.generate(
            model,
            prompt,
            temperature=temperature,
            seed=self.config.seed,
            json_mode=json_mode,
            max_tokens=max_tokens,
        )
        self.telemetry.total_calls += 1
        self.telemetry.prompt_tokens += resp.prompt_tokens
        self.telemetry.completion_tokens += resp.completion_tokens
        self.telemetry.total_tokens += resp.prompt_tokens + resp.completion_tokens
        self.telemetry.elapsed_sec = round(time.perf_counter() - self.start_time, 3)

        if self.use_cache:
            self.cache.set(
                cache_key,
                {
                    "text": resp.text,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                },
            )
        return resp

    def complete_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        role: Literal["generator", "judge"] = "generator",
        temperature: float = 0.0,
        max_tokens: int = 1400,
        max_repairs: int = 2,
        fallback_fn: Callable[[], T] | None = None,
    ) -> tuple[T, bool]:
        """Request JSON, validate with Pydantic, repair up to max_repairs, else deterministic fallback.

        Returns (validated_model, used_fallback).
        """
        raw_text = ""
        last_error = ""
        try:
            resp = self.complete_text(
                prompt,
                role=role,
                temperature=temperature,
                json_mode=True,
                max_tokens=max_tokens,
            )
            raw_text = resp.text
        except BudgetExceededError:
            raise
        except Exception as exc:
            last_error = f"LLM transport error: {exc}"

        if raw_text:
            try:
                payload = extract_json_payload(raw_text)
                return schema.model_validate_json(payload), False
            except (ValidationError, ValueError) as exc:
                last_error = str(exc)

        repair_template = load_prompt("json_repair_v1.txt")
        schema_desc = json.dumps(schema.model_json_schema(), indent=2)

        for _ in range(max_repairs):
            if not raw_text:
                break
            self.telemetry.json_repairs += 1
            repair_prompt = repair_template.format(
                schema_description=schema_desc,
                error_message=last_error[:600],
                raw_output=raw_text[:2500],
            )
            try:
                repair_resp = self.complete_text(
                    repair_prompt,
                    role=role,
                    temperature=0.0,
                    json_mode=True,
                    max_tokens=max_tokens,
                )
                raw_text = repair_resp.text
                payload = extract_json_payload(raw_text)
                return schema.model_validate_json(payload), False
            except BudgetExceededError:
                raise
            except (ValidationError, ValueError, Exception) as exc:
                last_error = str(exc)

        if fallback_fn is not None:
            self.telemetry.deterministic_fallbacks += 1
            return fallback_fn(), True
        raise ValueError(f"Failed to produce valid {schema.__name__}: {last_error}")
