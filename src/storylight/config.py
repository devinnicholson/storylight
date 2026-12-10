from typing import Annotated, Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="STORYLIGHT_",
        extra="ignore",
    )

    model_backend: Literal["ollama", "openai", "fake"] = "ollama"
    model_name: str = "gemma3:1b-it-q4_K_M"
    model_base_url: str = "http://127.0.0.1:11434"
    model_api_key: str = ""
    model_timeout_seconds: float = 180.0
    model_keep_alive: str = "10m"
    model_context_tokens: Annotated[int, Field(ge=2_048, le=32_768)] = 8_192
    model_max_output_tokens: Annotated[int, Field(ge=64, le=8_192)] = 4_096
    model_require_gpu: bool = False
