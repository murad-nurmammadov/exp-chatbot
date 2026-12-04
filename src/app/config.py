from pydantic import SecretStr, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    anthropic_api_key: SecretStr = Field(...)
    openai_api_key: SecretStr = Field(...)
    chat_model: str = "claude-haiku-5-5"
    embedding_model: str = "text-embedding-3-small"
    decision_model: str = "gpt-6-luna"
    chroma_dir: str = "./data/chroma"
    chunk_size: int = 800
    chunk_overlap: int = 150
    rag_threshold: float = 0.5  # probability cutoff for the Decision API predicate
    top_k_retrieve: int = 5  # per expanded query
    top_k_rerank: int = 4  # final chunks sent to Claude
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
