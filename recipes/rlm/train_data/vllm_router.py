"""A Router for our own vLLM server (OpenAI-compatible), used for training rollouts.

It keeps the evaluation Router's ledger, request cache and retry logic (halo_eval.models.router)
and changes only what a self-hosted server needs:
  - the endpoint is the server URL, and the cost of a call is 0 (the GPU is paid by the hour);
  - sampling is temperature 1.0 with a per-request seed, so samples differ and are reproducible;
  - the reasoning effort goes to the chat template (chat_template_kwargs.reasoning_effort);
  - the model's reasoning text is kept on the returned message as "_reasoning", so the
    training rows can include it. The RLM loop does not pass it back to the model, as in the
    evaluation (reasoning is excluded between turns).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from halo_eval.models.errors import ProviderError  # noqa: E402
from halo_eval.models.router import OpenAIRouter  # noqa: E402

MODEL = "thinkingmachines/inkling-2-mini"  # start vLLM with --served-model-name thinkingmachines/inkling-2-mini


class VLLMRouter(OpenAIRouter):
    label = "vLLM"

    def __init__(self, ledger, url, tokens, seed, effort, temperature=1.0, api_key="none"):
        super().__init__(ledger, api_key, MODEL, "vLLM", (0.0, 0.0), tokens, seed, effort,
                         unit_prices=(0.0, 0.0, 0.0))
        self.endpoint = url.rstrip("/") + "/v1/chat/completions"
        self.temperature = temperature

    def request_timeout(self):
        return 600

    def build_payload(self, messages, max_tokens, tools):
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": self.temperature, "seed": self.seed}
        if self.effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": self.effort}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        return payload

    def record_response(self, key, response, role, usage):
        """The evaluation Router's record_response, without the Google cases, keeping reasoning."""
        try:
            choice = response["choices"][0]
            visible = choice.get("message") or {}
            message = {k: visible[k] for k in ("role", "content", "tool_calls") if k in visible}
            message.setdefault("content", "")
            message.setdefault("role", "assistant")
            if message["content"] is None:
                message["content"] = ""
            reasoning = visible.get("reasoning_content") or visible.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                message["_reasoning"] = reasoning
        except (KeyError, IndexError, TypeError) as exc:
            self.ledger.save_receipt(key, response, "Malformed vLLM response: " + str(exc))
            raise ProviderError("Malformed vLLM response.") from exc
        selected = {k: response.get(k) for k in ("id", "provider", "model", "created", "service_tier")}
        selected.update(message=message, usage=usage, finish=choice.get("finish_reason"), native_finish=None)
        # Saved whole in the ledger, so a cached replay returns the same message, reasoning included.
        self.ledger.finish(key, "done", answer=selected, usd=usage["cost"])
        return self.scored_message(selected)
