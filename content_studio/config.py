"""Settings read from environment variables, with an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROLES = ("researcher", "outliner", "writer", "fact_checker", "editor", "seo")

# Default local model per agent role. Heavier reasoning and writing roles get
# the 7B model; query planning and SEO metadata are short structured tasks that
# a 3B model handles well and much faster on a CPU.
DEFAULT_MODELS = {
    "researcher": "qwen2.5:3b",
    "outliner": "qwen2.5:7b",
    "writer": "qwen2.5:7b",
    "fact_checker": "qwen2.5:7b",
    "editor": "qwen2.5:7b",
    "seo": "qwen2.5:3b",
}


def load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines into os.environ without overriding real variables."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    ollama_base_url: str = "http://127.0.0.1:11434"
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))
    embed_model: str = "nomic-embed-text"
    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 8192
    # Layers offloaded to the GPU; None lets Ollama decide, 0 forces CPU only
    # (needed where Ollama's GPU backend crashes, e.g. some Intel Arc laptops).
    num_gpu: int | None = None
    request_timeout_s: int = 600
    top_k_per_query: int = 4
    max_sources: int = 10
    max_revisions: int = 2
    max_approval_rounds: int = 2

    def model_for(self, role: str) -> str:
        return self.models[role]

    @classmethod
    def from_env(cls) -> "Settings":
        default_model = os.environ.get("MODEL_DEFAULT")
        models = {}
        for role in ROLES:
            models[role] = (
                os.environ.get(f"MODEL_{role.upper()}")
                or default_model
                or DEFAULT_MODELS[role]
            )
        return cls(
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL", cls.ollama_base_url),
            models=models,
            embed_model=os.environ.get("EMBED_MODEL", cls.embed_model),
            temperature=_float("LLM_TEMPERATURE", cls.temperature),
            seed=_int("LLM_SEED", cls.seed),
            num_ctx=_int("LLM_NUM_CTX", cls.num_ctx),
            num_gpu=_int("LLM_NUM_GPU", -1) if os.environ.get("LLM_NUM_GPU", "").strip() else None,
            request_timeout_s=_int("LLM_TIMEOUT_S", cls.request_timeout_s),
            max_revisions=_int("MAX_REVISIONS", cls.max_revisions),
        )
