"""
Tests for the forecaster max_tokens cap and its retry. No model is called:
litellm's acompletion is replaced by a mock that returns ready-made responses.

Run from the repository root:
    uv run python -m unittest discover -s tests -v
"""

import asyncio
import os
import sys
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from litellm import ModelResponse  # noqa: E402
from litellm.types.utils import (  # noqa: E402
    Choices,
    CompletionTokensDetailsWrapper,
    Message,
    Usage,
)

import forecaster_llm  # noqa: E402
from forecaster_llm import UNCAPPED_MAX_TOKENS, ForecasterLlm  # noqa: E402

CAP = 9_000
MODEL = "openrouter/anthropic/claude-sonnet-5.5"


def response(
    content: str, finish_reason: str, completion_tokens: int, reasoning_tokens: int | None = None
) -> ModelResponse:
    details = (
        CompletionTokensDetailsWrapper(reasoning_tokens=reasoning_tokens)
        if reasoning_tokens is not None
        else None
    )
    return ModelResponse(
        choices=[
            Choices(
                index=0,
                finish_reason=finish_reason,
                message=Message(role="assistant", content=content),
            )
        ],
        usage=Usage(
            prompt_tokens=4_000,
            completion_tokens=completion_tokens,
            total_tokens=4_000 + completion_tokens,
            completion_tokens_details=details,
        ),
        model=MODEL,
    )


CUT_OFF = response("(a) Time left: 9 days. (b) If nothing changed", "length", CAP)
FULL = response("(a) ... (f) ...\nProbability: 40%", "stop", 12_000)


def forecaster(max_tokens: int | None = CAP) -> ForecasterLlm:
    return ForecasterLlm(
        model=MODEL, temperature=0.3, timeout=160, allowed_tries=2, max_tokens=max_tokens
    )


class ForecasterCapTest(unittest.IsolatedAsyncioTestCase):
    async def test_cap_is_sent_and_a_finished_answer_is_returned(self) -> None:
        mock = AsyncMock(return_value=response("Probability: 40%", "stop", 800))
        with patch.object(forecaster_llm, "acompletion", mock):
            answer = await forecaster().invoke("Will it happen?")
        self.assertEqual(answer, "Probability: 40%")
        self.assertEqual(mock.await_count, 1)
        self.assertEqual(mock.await_args.kwargs["max_tokens"], CAP)

    async def test_answer_cut_off_at_cap_is_retried_once_at_old_limit(self) -> None:
        mock = AsyncMock(side_effect=[CUT_OFF, FULL])
        with patch.object(forecaster_llm, "acompletion", mock):
            with self.assertLogs("forecaster_llm", level="WARNING") as logs:
                answer = await forecaster().invoke("Will it happen?")
        self.assertEqual(answer, "(a) ... (f) ...\nProbability: 40%")
        self.assertEqual(mock.await_count, 2)
        self.assertEqual(
            [call.kwargs["max_tokens"] for call in mock.await_args_list],
            [CAP, UNCAPPED_MAX_TOKENS],
        )
        self.assertIn("stopped at the max_tokens cap of 9000", logs.output[0])

    async def test_retry_leaves_the_shared_cap_unchanged(self) -> None:
        llm = forecaster()
        with patch.object(forecaster_llm, "acompletion", AsyncMock(side_effect=[CUT_OFF, FULL])):
            await llm.invoke("Will it happen?")
        self.assertEqual(llm.litellm_kwargs["max_tokens"], CAP)

    async def test_retries_only_once(self) -> None:
        still_cut_off = response("still cut off", "length", UNCAPPED_MAX_TOKENS)
        mock = AsyncMock(side_effect=[CUT_OFF, still_cut_off])
        with patch.object(forecaster_llm, "acompletion", mock):
            answer = await forecaster().invoke("Will it happen?")
        self.assertEqual(mock.await_count, 2)
        self.assertEqual(answer, "still cut off")

    async def test_cap_switched_off_sends_no_max_tokens_and_never_retries(self) -> None:
        mock = AsyncMock(return_value=response("cut off", "length", UNCAPPED_MAX_TOKENS))
        with patch.object(forecaster_llm, "acompletion", mock):
            await forecaster(max_tokens=0).invoke("Will it happen?")
        self.assertEqual(mock.await_count, 1)
        self.assertNotIn("max_tokens", mock.await_args.kwargs)

    async def test_only_the_cut_off_call_of_five_parallel_calls_is_retried(self) -> None:
        llm = forecaster()
        finished = response("Probability: 40%", "stop", 900)
        replies = {"q1": [finished], "q2": [finished], "q3": [CUT_OFF, FULL],
                   "q4": [finished], "q5": [finished]}

        async def fake_acompletion(messages, **kwargs):
            await asyncio.sleep(0)
            prompt = messages[-1]["content"]
            return replies[prompt].pop(0)

        mock = AsyncMock(side_effect=fake_acompletion)
        with patch.object(forecaster_llm, "acompletion", mock):
            answers = await asyncio.gather(*(llm.invoke(p) for p in replies))
        self.assertEqual(mock.await_count, 6)
        self.assertEqual(answers[2], "(a) ... (f) ...\nProbability: 40%")
        self.assertEqual(llm.litellm_kwargs["max_tokens"], CAP)

    async def test_each_call_logs_billed_tokens_including_reasoning(self) -> None:
        mock = AsyncMock(return_value=response("Probability: 40%", "stop", 2_300, 1_500))
        with patch.object(forecaster_llm, "acompletion", mock):
            with self.assertLogs("forecaster_llm", level="INFO") as logs:
                await forecaster().invoke("Will it happen?")
        self.assertIn(
            "completion_tokens=2300 reasoning_tokens=1500 prompt_tokens=4000 "
            "finish_reason=stop max_tokens=9000",
            logs.output[0],
        )


if __name__ == "__main__":
    unittest.main()
