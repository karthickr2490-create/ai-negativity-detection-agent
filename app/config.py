from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables."""

    app_name: str = "AI Negativity Detection Agent"
    app_version: str = "1.0.0"
    environment: str = "development"

    ollama_host: str = "http://localhost:11434"
    model_name: str = "qwen3.5:9b"
    keep_alive: str = "30m"
    ollama_timeout_seconds: float = Field(default=180.0, gt=0)

    default_warning_threshold: int = Field(default=40, ge=0, le=100)
    default_max_context_messages: int = Field(default=8, ge=1, le=50)
    maximum_allowed_messages: int = Field(default=100, ge=1, le=500)

    api_key: str | None = None
    cors_origins: str = "*"
    warm_model_on_startup: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    def parsed_cors_origins(self) -> list[str]:
        value = self.cors_origins.strip()
        if value == "*":
            return ["*"]
        return [
            item.strip()
            for item in value.split(",")
            if item.strip()
        ]


@lru_cache
def get_settings() -> Settings:
    return Settings()
