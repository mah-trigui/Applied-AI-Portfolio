"""Runtime settings from environment variables (optionally a .env file)."""
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    # provider:model-id, e.g. groq:llama-3.3-70b-versatile
    gen_model: str = ""
    # comma-separated specs tried in order when the primary fails or times out
    fallback_models: str = ""
    # grades answers in the evaluation; use a different model from gen_model
    judge_model: str = ""
    llm_timeout_s: float = 90.0
    llm_max_retries: int = 1
    llm_max_tokens: int = 0  # 0 = provider default (reasoning models need room)
    llm_cache: bool = True

    var_dir: Path = Field(default=ROOT / "var", validation_alias="TELCONOVA_VAR_DIR")
    api_key: str = Field(default="", validation_alias="TELCONOVA_API_KEY")
    world_seed: int = 7
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    @property
    def db_path(self) -> Path:
        return self.var_dir / "warehouse.duckdb"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    env_file = Path(os.environ.get("TELCONOVA_ENV_FILE", ROOT / ".env"))
    if env_file.is_file():
        load_dotenv(env_file, override=False)
    settings = Settings()
    settings.var_dir.mkdir(parents=True, exist_ok=True)
    return settings
