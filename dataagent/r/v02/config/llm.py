from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider, create_async_http_client
from pydantic_ai.settings import ModelSettings
from pydantic_settings import BaseSettings, SettingsConfigDict

ModelProvider = Literal["openrouter", "vllm"]


class BaseLLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_url: str
    api_key: str
    model_name: str
    max_tokens: int | None = None
    thinking_enabled: bool | None = None
    provider: ModelProvider

    def build_model(self, *, request_timeout_seconds: int | None = None) -> OpenAIChatModel:
        http_client = None
        if request_timeout_seconds is not None:
            http_client = create_async_http_client(timeout=request_timeout_seconds)
        provider = OpenAIProvider(base_url=self.base_url, api_key=self.api_key, http_client=http_client)
        settings: ModelSettings = {
            "temperature": 0.0,
            "seed": 1024,
        }
        if self.max_tokens is not None:
            settings["max_tokens"] = self.max_tokens
        extra_body = self.extra_body()
        if extra_body:
            settings["extra_body"] = extra_body
        return OpenAIChatModel(self.model_name, provider=provider, settings=settings)

    def extra_body(self) -> dict[str, Any]:
        return {}


class OpenRouterLLMConfig(BaseLLMConfig):
    provider: Literal["openrouter"] = "openrouter"

    def extra_body(self) -> dict[str, Any]:
        return {
            "reasoning": {
                "enabled": True if self.thinking_enabled is None else self.thinking_enabled,
            },
            "provider": {
                # NOTE: Parasail で tool call が plain text JSON として返る事例が出たため除外する。
                "ignore": ["parasail"],
            },
        }


class VLLMLLMConfig(BaseLLMConfig):
    provider: Literal["vllm"] = "vllm"

    def extra_body(self) -> dict[str, Any]:
        if self.thinking_enabled is not None:
            return {
                "chat_template_kwargs": {
                    "enable_thinking": self.thinking_enabled,
                },
            }
        return {}


LLMConfig = OpenRouterLLMConfig | VLLMLLMConfig


class LLMRoleConfig(BaseModel):
    """Per-role wrapper that pairs an LLM endpoint config with role-level timeouts."""

    model_config = ConfigDict(frozen=True)

    model: LLMConfig
    model_request_timeout_seconds: int | None = 120
    timeout_seconds: int | None = 120

    def build_model(self, *, request_timeout_seconds: int | None = None) -> OpenAIChatModel:
        timeout_seconds = self.model_request_timeout_seconds
        if request_timeout_seconds is not None:
            timeout_seconds = request_timeout_seconds
        return self.model.build_model(request_timeout_seconds=timeout_seconds)


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    main: LLMRoleConfig
    output_field_reviewer: LLMRoleConfig
    attempt_handoff: LLMRoleConfig
    hint_agent: LLMRoleConfig
    verify: LLMRoleConfig
    final_select: LLMRoleConfig


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore")

    model_api_url: str = Field(default="", validation_alias="MODEL_API_URL")
    model_api_key: str = Field(default="", validation_alias="MODEL_API_KEY")
    model_name: str = Field(default="", validation_alias="MODEL_NAME")


def load_model_config(env: dict[str, str] | None = None) -> ModelConfig:
    settings = AppSettings.model_validate(env) if env is not None else AppSettings()
    model = _load_llm_config(settings)
    role_model = model.model_copy(update={"max_tokens": 16_384, "thinking_enabled": False})
    main_model = role_model.model_copy(update={"thinking_enabled": True})
    hint_model = model.model_copy(update={"max_tokens": 8_192, "thinking_enabled": False})
    return ModelConfig(
        main=LLMRoleConfig(model=main_model, model_request_timeout_seconds=None, timeout_seconds=None),
        output_field_reviewer=LLMRoleConfig(
            model=role_model,
            model_request_timeout_seconds=60,
            timeout_seconds=60,
        ),
        attempt_handoff=LLMRoleConfig(model=role_model),
        hint_agent=LLMRoleConfig(
            model=hint_model,
            model_request_timeout_seconds=45,
            timeout_seconds=45,
        ),
        # NOTE: 検証ステージ全体の時間管理はオーケストレータ側 (VERIFY_STAGE_TIMEOUT_SECONDS) で行う
        verify=LLMRoleConfig(
            model=role_model,
            model_request_timeout_seconds=120,
            timeout_seconds=None,
        ),
        # NOTE: 最終採用 stage 全体の時間管理は orchestrator 側で行う
        final_select=LLMRoleConfig(
            model=role_model,
            model_request_timeout_seconds=120,
            timeout_seconds=None,
        ),
    )


def _load_llm_config(settings: AppSettings) -> LLMConfig:
    model_api_url = settings.model_api_url.strip()
    model_api_key = settings.model_api_key.strip()
    model_name = settings.model_name.strip()
    missing = [
        name
        for name, value in (
            ("MODEL_API_URL", model_api_url),
            ("MODEL_API_KEY", model_api_key),
            ("MODEL_NAME", model_name),
        )
        if not value
    ]
    if missing:
        raise RuntimeError(f"Model configuration is missing required environment variables: {', '.join(missing)}")

    config_type = OpenRouterLLMConfig if "openrouter.ai" in model_api_url.lower() else VLLMLLMConfig
    return config_type(base_url=model_api_url, api_key=model_api_key, model_name=model_name)
