from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler

from flint.config import settings


def get_llm(schema=None):
    primary = init_chat_model(
        settings.llm_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )
    if schema is not None:
        if settings.llm_model.startswith("openai:"):
            primary = primary.with_structured_output(
                schema,
                method="function_calling",
                strict=False,
            )
        else:
            primary = primary.with_structured_output(schema)

    if not settings.fallback_model:
        return primary

    backup = init_chat_model(
        settings.fallback_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )

    if schema is not None:
        if settings.fallback_model.startswith("openai:"):
            backup = backup.with_structured_output(
                schema,
                method="function_calling",
                strict=False,
            )
        else:
            backup = backup.with_structured_output(schema)

    return primary.with_fallbacks([backup])

class TokenUsageCallback(BaseCallbackHandler):

    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.model_used = ""

    def on_llm_end(self, response, **kwargs):

        message = response.generations[0][0].message

        usage = message.usage_metadata or {}
        metadata = message.response_metadata or {}

        self.prompt_tokens += usage.get("input_tokens", 0)
        self.completion_tokens += usage.get("output_tokens", 0)
        self.total_tokens += usage.get("total_tokens", 0)

        self.model_used = (
            metadata.get("model_name")
            or metadata.get("model")
            or self.model_used
        )

    def get_token_usage(self):
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


    
    
  