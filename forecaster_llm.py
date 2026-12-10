"""
The model used for the five forecaster calls, with an optional cap on each call's
output tokens.

OpenRouter holds back credit for the most a call could cost, set by its
max_tokens, for as long as the call runs. With no max_tokens set it assumes
65,536 output tokens, so five forecaster calls running in parallel hold credit
for 327,680 output tokens, and calls are refused when that is more than the
account can cover. A lower max_tokens shrinks the hold.

A forecaster answer that reaches the cap would lose its last line, the final
forecast. So a call that stops at the cap is retried once with the old 65,536
limit and a warning is logged: the worst case is the behaviour without a cap.

Every forecaster call also logs the tokens it was billed for, reasoning tokens
included, and why it stopped, so the cap can be checked against real usage.
"""

from __future__ import annotations

import logging
from typing import Any

from forecasting_tools import GeneralLlm
from litellm import ModelResponse, acompletion

logger = logging.getLogger(__name__)

# The output limit OpenRouter applies to a request that sets none. Its credit
# refusals quote it: "You requested up to 65536 tokens".
UNCAPPED_MAX_TOKENS = 65_536

# Finish reasons that mean the answer was cut off at max_tokens.
STOPPED_AT_LIMIT = ("length", "max_tokens")


class ForecasterLlm(GeneralLlm):
    """
    A GeneralLlm for the forecaster calls. Pass max_tokens to cap each call's
    output; 0 or None sends no max_tokens, as before.
    """

    def __init__(self, *args: Any, max_tokens: int | None = None, **kwargs: Any) -> None:
        if max_tokens:
            kwargs["max_tokens"] = max_tokens
        super().__init__(*args, **kwargs)

    async def _call_litellm(self, prompt: Any) -> ModelResponse:
        if self.responses_api:
            return await super()._call_litellm(prompt)
        response = await self._complete(prompt, self.litellm_kwargs)
        cap = self.litellm_kwargs.get("max_tokens")
        if cap is None or cap >= UNCAPPED_MAX_TOKENS or not stopped_at_limit(response):
            return response
        logger.warning(
            f"Forecaster call stopped at the max_tokens cap of {cap}; "
            f"retrying once with max_tokens={UNCAPPED_MAX_TOKENS}"
        )
        # A copy, not an edit: the five forecaster calls share this object and
        # run at the same time.
        retry_kwargs = {**self.litellm_kwargs, "max_tokens": UNCAPPED_MAX_TOKENS}
        return await self._complete(prompt, retry_kwargs)

    async def _complete(self, prompt: Any, kwargs: dict[str, Any]) -> ModelResponse:
        response = await acompletion(
            messages=self.model_input_to_message(prompt), **kwargs
        )
        assert isinstance(response, ModelResponse)
        log_usage(response, kwargs.get("max_tokens"))
        return response


def stopped_at_limit(response: ModelResponse) -> bool:
    return bool(response.choices) and response.choices[0].finish_reason in STOPPED_AT_LIMIT


def log_usage(response: ModelResponse, max_tokens: int | None) -> None:
    """One line per call with the billed tokens, for reviewing the cap later."""
    usage = getattr(response, "usage", None)
    details = getattr(usage, "completion_tokens_details", None)
    finish_reason = response.choices[0].finish_reason if response.choices else None
    logger.info(
        "Forecaster call usage: "
        f"completion_tokens={getattr(usage, 'completion_tokens', None)} "
        f"reasoning_tokens={getattr(details, 'reasoning_tokens', None)} "
        f"prompt_tokens={getattr(usage, 'prompt_tokens', None)} "
        f"finish_reason={finish_reason} "
        f"max_tokens={max_tokens if max_tokens else 'unset'}"
    )
