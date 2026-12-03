import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# common prefix for all environment variables
def _env(name: str, default: str) -> str:
    return os.environ.get(f"CAFE_{name}", default)


@dataclass(frozen=True, slots=True)
class Settings:
    documents_path: Path = field(
        default_factory=lambda: Path(_env("DOCUMENTS_PATH", str(PROJECT_ROOT / "data/documents")))
    )
    chroma_path: Path = field(
        default_factory=lambda: Path(_env("CHROMA_PATH", str(PROJECT_ROOT / "chroma_db")))
    )
    collection_name: str = field(default_factory=lambda: _env("COLLECTION", "knowledge"))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    )
    chunking: str = field(default_factory=lambda: _env("CHUNKING", "paragraph"))
    default_top_k: int = field(default_factory=lambda: int(_env("TOP_K", "5")))
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "groq"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", ""))
    max_agent_steps: int = field(default_factory=lambda: int(_env("MAX_STEPS", "8")))
    assistant_description: str = field(
        default_factory=lambda: _env(
            "ASSISTANT_DESCRIPTION", "a friendly information assistant for a small café"
        )
    )


@dataclass(frozen=True, slots=True)
class LLMEndpoint:
    base_url: str
    api_key_env: str
    default_model: str


LLM_PROVIDERS: dict[str, LLMEndpoint] = {
    "groq": LLMEndpoint("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "openrouter": LLMEndpoint(
        "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct"
    ),
}


def load_settings() -> Settings:
    return Settings()
