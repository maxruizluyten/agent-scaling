from typing import Dict, Literal, Optional

import litellm
from pydantic import BaseModel, model_validator
from typing_extensions import Self

from agent_scaling.llm.litellm_lc import ChatLiteLLMLC


class LLMParams(BaseModel):
    """
    see litellm.completion() for parameter details
    """

    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    top_p: Optional[float] = None
    frequency_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    stop: Optional[list[str]] = None
    # widened (multi-agent-training): litellm 1.75.x maps reasoning_effort
    # "disable" -> thinkingConfig{thinkingBudget:0, includeThoughts:False} for
    # vertex_ai/gemini, the ONLY verifiable way to turn thinking OFF on the
    # grader (the JUDGE role). The upstream Literal could not express "off"; we
    # add "disable" so scaffolds can honor run_defaults.thinking_for("judge").
    reasoning_effort: Optional[Literal["low", "medium", "high", "disable"]] = None
    # cache controls: https://docs.litellm.ai/docs/proxy/caching#dynamic-cache-controls
    cache: Optional[Dict[Literal["no-cache", "no-store"], bool]] = None
    # added (multi-agent-training): point LiteLLM at an OpenAI-compatible base_url
    # (our vLLM endpoints) or leave None for native providers (vertex_ai/*).
    api_base: Optional[str] = None
    api_key: Optional[str] = None

    @model_validator(mode="after")
    def check_cache(self) -> Self:
        if not self.cache:
            self.cache = {}
        return self


class LLMConfig(BaseModel):
    """
    use litellm.get_valid_models() to see model names
    """

    params: LLMParams
    model: str = "gemini/gemini-2.0-flash"

    def get_llm(self) -> ChatLiteLLMLC:
        # Disable litellm's internal retries - key rotation in ChatLiteLLMLC handles this
        litellm.num_retries = 0
        litellm.request_timeout = 120

        params = self.params.model_dump(exclude={"cache"})
        api_base = params.pop("api_base", None)
        api_key = params.pop("api_key", None)
        extra = {}
        if api_base is not None:
            extra["api_base"] = api_base
        if api_key is not None:
            extra["api_key"] = api_key

        # routed (multi-agent-training): ChatLiteLLM is a pydantic model with
        # extra="ignore", so a top-level reasoning_effort= kwarg is SILENTLY
        # DROPPED (never reaches litellm) — a fail-silently trap. The only field
        # langchain_litellm forwards verbatim into client.completion() is
        # model_kwargs, so reasoning_effort MUST go there to actually toggle
        # thinking. Verified: model_kwargs.reasoning_effort -> litellm ->
        # thinkingConfig.thinkingBudget. cf. patches/agent_scaling, NOTES.md.
        reasoning_effort = params.pop("reasoning_effort", None)
        if reasoning_effort is not None:
            extra["model_kwargs"] = {"reasoning_effort": reasoning_effort}

        return ChatLiteLLMLC(
            model=self.model,
            max_retries=1,  # Disable tenacity retries in langchain_litellm
            **params,
            **extra,
        )
