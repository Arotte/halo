"""Router: sends one chat request to OpenRouter (via curl), with ledger reservation, caching and retries."""

import hashlib
import json
import math
import os
import random
import re
import subprocess
import tempfile
import time
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

from .errors import (
    EMPTY_RESPONSE_502,
    TLS_CONNECT_TIMEOUT,
    GenerationNotFound,
    PendingReceipt,
    ProviderError,
    Rejected,
)
from .ledger import encode, unpacked, valid_charge

URL = "https://openrouter.ai/api/v1/chat/completions"


def google_tool_schema(schema):
    """Remove the BFCL-only optional marker. JSON Schema declares mandatory fields in required."""
    if not isinstance(schema, dict):
        return schema
    result = {key: value for key, value in schema.items() if key != "optional"}
    if "properties" in result:
        result["properties"] = {
            name: google_tool_schema(value)
            for name, value in result["properties"].items()
        }
    if "items" in result:
        result["items"] = google_tool_schema(result["items"])
    return result


def key_from_file(path, name="OPENROUTER_API_KEY"):
    key = os.environ.get(name)
    if not key and path:
        for line in Path(path).read_text().splitlines():
            m = re.fullmatch(
                r"\s*(?:export\s+)?" + name + r"\s*=\s*(.*?)\s*", line
            )
            if m:
                key = m[1].strip("\"'")
                break
    if not key or not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
        raise ValueError("No valid " + name + ".")
    return key



class Router:
    endpoint = URL
    label = "OpenRouter"

    def __init__(
        self,
        ledger,
        key,
        model,
        provider,
        prices,
        tokens,
        seed,
        effort,
        send_seed=True,
        service_tier=None,
    ):
        self.ledger, self.key, self.model, self.provider = ledger, key, model, provider
        self.tier = service_tier
        self.prices, self.tokens, self.seed, self.effort, self.send_seed = (
            prices,
            tokens,
            seed,
            effort,
            send_seed,
        )

    def call(self, messages, role, max_tokens, tools, refs):
        payload = self.build_payload(messages, max_tokens, tools)
        return self.dispatch(payload, messages, role, max_tokens, tools, refs)

    def build_payload(self, messages, max_tokens, tools):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.6,
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "provider": {
                "only": [self.provider],
                "allow_fallbacks": False,
                "require_parameters": True,
                "max_price": {
                    "prompt": self.prices[0],
                    "completion": self.prices[1],
                    "request": 0,
                },
            },
        }
        if self.tier:
            payload["service_tier"] = self.tier
            if self.provider == "Google AI Studio" and self.tier == "flex":
                payload["provider"]["only"] = ["google-ai-studio/flex"]
        if self.send_seed:
            payload["seed"] = self.seed
        if self.effort:
            payload["reasoning"] = {"effort": self.effort, "exclude": True}
        if tools:
            if self.provider == "Google AI Studio":
                tools = [
                    {
                        **tool,
                        "function": {
                            **tool["function"],
                            "parameters": google_tool_schema(
                                tool["function"]["parameters"]
                            ),
                        },
                    }
                    for tool in tools
                ]
            payload.update(tools=tools, tool_choice="auto")
        return payload

    def request_timeout(self):
        return 180

    def charged_usage(self, response):
        """The usage block with the provider-reported charge in usage.cost."""
        return response.get("usage") or {}

    def dispatch(self, payload, messages, role, max_tokens, tools, refs):
        key = hashlib.sha256(encode(payload)).hexdigest()
        # Exact Mini input bound with template slack. Other tokenizers use a conservative UTF-8 byte bound.
        approx = (
            self.tokens.chat_count(messages, tools) + 128
            if self.model.lower() == "thinkingmachines/inkling-2-mini"
            else len(encode(messages)) + len(encode(tools)) + 256
        )
        reserve = (approx * self.prices[0] + max_tokens * self.prices[1]) / 1_000_000
        try:
            key, cached = self.ledger.reserve(key, payload, role, reserve)
        except PendingReceipt as held:
            refs.append({"role": role, "key": held.key, "reused": True})
            return self.resolve_receipt(held.key, held.raw, role)
        refs.append({"role": role, "key": key, "reused": cached is not None})
        if cached is not None:
            return self.scored_message(cached)
        try:
            response = self.post(payload)
        except Exception as exc:
            # Ambiguous transport failures retain their reservations until reconciled.
            state = "rejected" if isinstance(exc, Rejected) else "unknown"
            self.ledger.finish(key, state, error=str(exc)[:1200])
            raise
        usage = self.charged_usage(response)
        if not isinstance(usage, dict) or not valid_charge(usage.get("cost")):
            self.ledger.save_receipt(
                key, response, "Incomplete provider usage; raw response retained."
            )
            return self.resolve_receipt(key, response, role)
        return self.record_response(key, response, role, usage)

    def malformed_google_function(self, key, response):
        """Recognize the native model error only on a text request with client-side tools."""
        if (
            self.provider != "Google AI Studio"
            or response.get("provider") != self.provider
            or response.get("model") != self.model
        ):
            return False
        choices = response.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            return False
        ch = choices[0]
        msg = ch.get("message")
        if (
            ch.get("finish_reason") != "error"
            or ch.get("native_finish_reason") != "MALFORMED_FUNCTION_CALL"
            or not isinstance(msg, dict)
            or msg.get("role") != "assistant"
            or any(v for k, v in msg.items() if k != "role")
            or response.get("error")
        ):
            return False
        with closing(self.ledger.connect()) as c:
            saved = c.execute(
                "select request from calls where key=?", (key,)
            ).fetchone()
        if not saved:
            return False
        req = unpacked(saved[0])
        allowed = {
            "model",
            "messages",
            "temperature",
            "top_p",
            "max_tokens",
            "provider",
            "seed",
            "service_tier",
            "tools",
            "tool_choice",
            "reasoning",
        }
        tools = req.get("tools")
        return (
            not (set(req) - allowed)
            and isinstance(tools, list)
            and bool(tools)
            and all(t.get("type") == "function" for t in tools)
            and all(
                isinstance(m.get("content"), (str, type(None))) for m in req["messages"]
            )
        )

    def resolve_receipt(self, key, response, role):
        """Recover usage by ID. Never repeat the completion request."""
        generation_id = response.get("id")
        if not isinstance(generation_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,200}", generation_id
        ):
            raise ProviderError(
                "Incomplete provider usage; saved response has no usable generation ID."
            )
        try:
            data = self.generation(generation_id)
        except GenerationNotFound:
            if not self.malformed_google_function(key, response):
                raise
            return self.record_response(
                key,
                response,
                role,
                {
                    "cost": 0.0,
                    "cost_source": "openrouter_zero_completion_insurance",
                    "cost_reason": "Error finish, no delivered output, text input and only client-side functions.",
                },
            )
        if (
            data.get("id") != generation_id
            or data.get("provider_name") != self.provider
            or not valid_charge(data.get("total_cost"))
            or str(data.get("model", "")).lower()
            != str(response.get("model", "")).lower()
        ):
            raise ProviderError(
                "Incomplete or mismatched generation metadata. Reservation retained."
            )
        usage = (
            dict(response["usage"]) if isinstance(response.get("usage"), dict) else {}
        )
        usage.update(cost=data["total_cost"], cost_source="generation_metadata")
        for name, field in (
            ("prompt_tokens", "native_tokens_prompt"),
            ("completion_tokens", "native_tokens_completion"),
        ):
            if isinstance(data.get(field), int):
                usage.setdefault(name, data[field])
        return self.record_response(key, response, role, usage)

    def generation(self, generation_id):
        url = "https://openrouter.ai/api/v1/generation?" + urlencode(
            {"id": generation_id}
        )
        run = subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--connect-timeout",
                "10",
                "--max-time",
                "20",
                "--config",
                "-",
                "--write-out",
                "\n%{http_code}",
                url,
            ],
            input=f'header = "Authorization: Bearer {self.key}"\n',
            text=True,
            capture_output=True,
        )
        try:
            body, code = run.stdout.rsplit("\n", 1)
            if run.returncode == 0 and code == "404":
                err = json.loads(body).get("error")
                if (
                    isinstance(err, dict)
                    and err.get("code") == 404
                    and err.get("message") == f"Generation {generation_id} not found"
                ):
                    raise GenerationNotFound("Generation not found by OpenRouter.")
            if run.returncode == 0 and code == "200":
                data = json.loads(body).get("data")
                if isinstance(data, dict):
                    return data
        except (ValueError, AttributeError):
            pass
        raise ProviderError("Generation metadata unavailable. Reservation retained.")

    def record_response(self, key, response, role, usage):
        cost = usage["cost"]
        try:
            ch = response["choices"][0]
            visible = ch.get("message", {})
            msg = {
                k: visible[k] for k in ("role", "content", "tool_calls") if k in visible
            }
            if (
                self.provider == "Google AI Studio"
                and role == "rlm_root"
                and "reasoning_details" in visible
            ):
                msg["reasoning_details"] = visible["reasoning_details"]
            msg.setdefault("content", "")
            msg.setdefault("role", "assistant")
            selected = {
                k: response.get(k)
                for k in ("id", "provider", "model", "created", "service_tier")
            }
            selected.update(
                message=msg,
                usage=usage,
                finish=ch.get("finish_reason"),
                native_finish=ch.get("native_finish_reason"),
            )
            if self.malformed_google_function(key, response):
                self.ledger.save_receipt(
                    key, response, "Malformed native model function call."
                )
                msg.update(
                    content="",
                    _response_status="invalid_tool_envelope",
                    _native_finish_reason="MALFORMED_FUNCTION_CALL",
                )
        except Exception as exc:
            self.ledger.save_receipt(
                key, response, "Incomplete usage or response data: " + str(exc)
            )
            # The amount is known even when the completion itself cannot be scored.
            selected = {
                k: response.get(k)
                for k in ("id", "provider", "model", "created", "service_tier")
            }
            selected.update(
                message={"role": "assistant", "content": ""},
                usage=usage,
                finish="error",
                native_finish=None,
            )
            self.ledger.finish(key, "done", answer=selected, usd=cost)
            raise ProviderError(
                "Provider charge saved; response is incomplete."
            ) from exc
        if self.google_recitation(selected):
            self.ledger.save_receipt(
                key, response, "Provider content block: RECITATION."
            )
        self.ledger.finish(key, "done", answer=selected, usd=cost)
        return self.scored_message(selected)

    def google_recitation(self, response):
        usage = response.get("usage") or {}
        return (
            self.provider == "Google AI Studio"
            and response.get("provider") == self.provider
            and self.model.startswith("google/gemini-")
            and response.get("model") == self.model
            and response.get("finish") == "error"
            and response.get("native_finish") == "RECITATION"
            and type(usage.get("completion_tokens")) is int
            and usage["completion_tokens"] == 0
            and valid_charge(usage.get("cost"))
            and usage["cost"] == 0
        )

    def scored_message(self, response):
        self.validate(response)
        if self.google_recitation(response):
            return {
                "role": "assistant",
                "content": "",
                "_response_status": "provider_content_block",
                "_native_finish_reason": "RECITATION",
            }
        return response["message"]

    def validate(self, response):
        def name(value):
            return re.sub(r"[^a-z0-9]", "", value.lower())

        model = response.get("model", "")
        if (
            name(response.get("provider", "")) != name(self.provider)
            or not (
                model.lower() == self.model
                or model.lower().startswith(self.model + "-")
            )
            or (self.tier and response.get("service_tier") not in (None, self.tier))
            or (
                response.get("finish") == "error"
                and not self.google_recitation(response)
                and not (
                    response.get("native_finish") == "MALFORMED_FUNCTION_CALL"
                    and response.get("message", {}).get("_response_status")
                    == "invalid_tool_envelope"
                )
            )
        ):
            raise ProviderError(
                "Unexpected provider, model or finish: " + str(response.get("id"))
            )

    def post(self, payload):
        # The header is supplied over stdin. Only the public model input enters the request file.
        # delete_on_close=False lets curl open the file on Windows too (Python 3.12+).
        with tempfile.NamedTemporaryFile(delete_on_close=False) as f:
            f.write(encode(payload))
            f.flush()
            deadline = (
                time.monotonic() + 600
                if self.provider == "Google AI Studio" and self.tier == "flex"
                else None
            )
            for attempt in range(5):
                timeout = (
                    math.ceil(deadline - time.monotonic())
                    if deadline is not None
                    else self.request_timeout()
                )
                if timeout <= 0:
                    raise Rejected(
                        "Gemini Flex retry deadline reached before dispatch."
                    )
                cmd = [
                    "curl",
                    "--silent",
                    "--show-error",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    str(timeout),
                    "--config",
                    "-",
                    "--header",
                    "Content-Type: application/json",
                    "--data-binary",
                    "@" + f.name,
                    "--write-out",
                    "\n%{http_code}",
                    self.endpoint,
                ]
                run = subprocess.run(
                    cmd,
                    input=f'header = "Authorization: Bearer {self.key}"\n',
                    text=True,
                    capture_output=True,
                )
                if run.returncode:
                    tls_timeout = (
                        run.returncode == 28
                        and run.stderr.strip() == TLS_CONNECT_TIMEOUT
                    )
                    if (run.returncode in (6, 7) or tls_timeout) and attempt < 4:
                        time.sleep(2**attempt + random.random())
                        continue
                    if tls_timeout:
                        raise Rejected("curl TLS handshake timed out before dispatch.")
                    if run.returncode in (6, 7):
                        raise Rejected(
                            f"curl connection failed before dispatch ({run.returncode})."
                        )
                    raise ProviderError(
                        f"Unconfirmed request, curl code {run.returncode}: {run.stderr[:160]}"
                    )
                body, code = run.stdout.rsplit("\n", 1)
                try:
                    data = json.loads(body)
                except ValueError:
                    data = {}
                error = data.get("error") if isinstance(data, dict) else None
                if (
                    code == "502"
                    and isinstance(error, dict)
                    and error.get("code") == 502
                    and error.get("message") == "Provider returned an empty response"
                    and error.get("metadata") == {"provider_name": self.provider}
                ):
                    raise Rejected(EMPTY_RESPONSE_502)
                if code == "429" and attempt < 4:
                    time.sleep(2**attempt + random.random())
                    continue
                if code == "200" and isinstance(data, dict):
                    return data
                if code in ("400", "401", "402", "403", "404", "422", "429"):
                    raise Rejected(
                        f"{self.label} {code}: {str(data.get('error', ''))[:800]}"
                    )
                raise ProviderError(
                    f"Unconfirmed provider result HTTP {code}: {str(data.get('error', ''))[:500]}"
                )
        raise ProviderError("No response.")


OPENAI_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIRouter(Router):
    """OpenAI Chat Completions with the same ledger, cache and reservations.

    OpenAI returns token counts but no charge, so usage.cost is computed from the
    counts at the standard unit prices given here (input, cached input, output per
    million tokens). Flex and cached discounts are applied only where these prices
    say so, so a recorded cost is never below the listed standard rate for the tier.
    """

    endpoint = OPENAI_URL
    label = "OpenAI"

    def __init__(self, *args, unit_prices=None, **kwargs):
        kwargs["send_seed"] = False
        super().__init__(*args, **kwargs)
        if not unit_prices or len(unit_prices) != 3:
            raise ValueError("OpenAI routing needs input, cached input and output prices.")
        self.unit_prices = unit_prices

    def request_timeout(self):
        return 900 if self.tier == "flex" else 300

    def build_payload(self, messages, max_tokens, tools):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
        }
        if self.tier:
            payload["service_tier"] = self.tier
        if self.effort:
            payload["reasoning_effort"] = self.effort
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        return payload

    def charged_usage(self, response):
        usage = response.get("usage")
        if not isinstance(usage, dict):
            return {}
        prompt, completion = usage.get("prompt_tokens"), usage.get("completion_tokens")
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") or 0
        if type(prompt) is not int or type(completion) is not int or type(cached) is not int:
            return {}
        price_in, price_cached, price_out = self.unit_prices
        out = dict(usage)
        out["cost"] = (
            (prompt - cached) * price_in + cached * price_cached + completion * price_out
        ) / 1_000_000
        out["cost_source"] = "computed_from_tokens_at_listed_prices"
        out["cache_read_tokens"] = cached
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if type(reasoning) is int:
            out["reasoning_tokens"] = reasoning
        response.setdefault("provider", self.provider)
        return out

    def resolve_receipt(self, key, response, role):
        raise ProviderError(
            "OpenAI response without usable token counts. Reservation retained."
        )
