"""Environment-backed ScholarTree configuration."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingBackend = Literal["bge-m3", "tfidf"]
RerankerBackend = Literal["bge-reranker", "lexical"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    llm_model: str = "deepseek-chat"
    embedding_backend: EmbeddingBackend = "tfidf"
    reranker_backend: RerankerBackend = "lexical"
    index_dir: Path = Path("data/index")
    checkpoint_db: Path = Path("data/checkpoints/scholartree.sqlite")
    trajectory_log_path: Path = Path("data/trajectories/het_trajectories.jsonl")
    semantic_scholar_api_key: SecretStr | None = None
