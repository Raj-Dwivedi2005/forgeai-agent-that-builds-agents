"""Configuration, environment loading, and deterministic seeding for ForgeAI."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field


def get_project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent


def get_prompts_dir() -> Path:
    """Return the versioned prompts directory."""
    return get_project_root() / "prompts"


def load_prompt(name: str) -> str:
    """Load a versioned prompt template from prompts/<name>."""
    path = get_prompts_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


class ForgeConfig(BaseModel):
    """Runtime configuration for ForgeAI pipeline and LLM client."""

    provider: str = Field(default="auto", description="auto | ollama | openai_compat | stub")
    ollama_base_url: str = Field(default="http://localhost:11434")
    generator_model: str = Field(default="qwen2.5:3b")
    judge_model: str = Field(default="llama3.2:3b")

    openai_base_url: str = Field(default="")
    openai_api_key: str = Field(default="")
    compat_generator_model: str = Field(default="llama-3.1-8b-instant")
    compat_judge_model: str = Field(default="gemma2-9b-it")

    seed: int = Field(default=42)
    cache_dir: Path = Field(default=Path(".forgeai_cache"))
    max_iterations: int = Field(default=3)
    max_questions: int = Field(default=3)
    token_budget: int = Field(default=250_000)
    latency_budget_sec: float = Field(default=900.0)
    groundability_threshold: float = Field(default=0.18)

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> ForgeConfig:
        """Load configuration from environment variables and optional .env file."""
        if env_file and env_file.exists():
            load_dotenv(env_file, override=False)
        else:
            default_env = get_project_root() / ".env"
            if default_env.exists():
                load_dotenv(default_env, override=False)
            else:
                load_dotenv(override=False)

        openai_key = (
            os.getenv("OPENAI_API_KEY")
            or os.getenv("GROQ_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("HF_TOKEN")
            or ""
        )
        openai_base = os.getenv("OPENAI_BASE_URL", "")
        if not openai_base:
            if os.getenv("GROQ_API_KEY"):
                openai_base = "https://api.groq.com/openai/v1"
            elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
                openai_base = "https://generativelanguage.googleapis.com/v1beta/openai"
            elif os.getenv("HF_TOKEN"):
                openai_base = "https://router.huggingface.co/v1"

        return cls(
            provider=os.getenv("FORGEAI_PROVIDER", "auto").strip().lower(),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            generator_model=os.getenv("FORGEAI_GENERATOR_MODEL", "qwen2.5:3b"),
            judge_model=os.getenv("FORGEAI_JUDGE_MODEL", "llama3.2:3b"),
            openai_base_url=openai_base.rstrip("/"),
            openai_api_key=openai_key,
            compat_generator_model=os.getenv(
                "FORGEAI_COMPAT_GENERATOR_MODEL", "llama-3.1-8b-instant"
            ),
            compat_judge_model=os.getenv("FORGEAI_COMPAT_JUDGE_MODEL", "gemma2-9b-it"),
            seed=int(os.getenv("FORGEAI_SEED", "42")),
            cache_dir=Path(os.getenv("FORGEAI_CACHE_DIR", ".forgeai_cache")),
            max_iterations=int(os.getenv("FORGEAI_MAX_ITERATIONS", "3")),
            max_questions=int(os.getenv("FORGEAI_MAX_QUESTIONS", "3")),
            token_budget=int(os.getenv("FORGEAI_TOKEN_BUDGET", "250000")),
            latency_budget_sec=float(os.getenv("FORGEAI_LATENCY_BUDGET_SEC", "900")),
            groundability_threshold=float(os.getenv("FORGEAI_GROUNDABILITY_THRESHOLD", "0.18")),
        )


def set_global_seed(seed: int) -> None:
    """Seed Python random and NumPy RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
