"""OpenAI routing: payload shape, computed charges and the request URL."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
import unittest

from halo_eval.models.errors import ProviderError
from halo_eval.models.ledger import Ledger
from halo_eval.models.router import OPENAI_URL, URL, OpenAIRouter, Router


class TokenCounter:
    def chat_count(self, messages, tools):
        return 100


def reply(usage):
    return {
        "id": "chatcmpl-1",
        "model": "gpt-6-luna-2026-10-01",
        "service_tier": "flex",
        "choices": [
            {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": usage,
    }


class OpenAIRouterTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "ledger.sqlite"
        self.router = OpenAIRouter(
            Ledger(self.path, 1.0),
            "offline",
            "gpt-6-luna",
            "OpenAI",
            (0.20, 1.00),
            TokenCounter(),
            17,
            "low",
            service_tier="flex",
            unit_prices=(0.20, 0.02, 1.00),
        )

    def test_payload_uses_openai_parameters(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        payload = self.router.build_payload([{"role": "user", "content": "q"}], 50, tools)
        self.assertEqual(payload["max_completion_tokens"], 50)
        self.assertEqual(payload["service_tier"], "flex")
        self.assertEqual(payload["reasoning_effort"], "low")
        self.assertEqual(payload["tool_choice"], "auto")
        for absent in ("provider", "max_tokens", "seed", "temperature", "reasoning"):
            self.assertNotIn(absent, payload)

    def test_charge_is_computed_from_tokens_including_cache(self):
        usage = {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 100_000,
            "prompt_tokens_details": {"cached_tokens": 600_000},
            "completion_tokens_details": {"reasoning_tokens": 80_000},
        }
        with mock.patch.object(OpenAIRouter, "post", return_value=reply(usage)):
            msg = self.router.call([{"role": "user", "content": "q"}], "direct", 50, None, [])
        self.assertEqual(msg["content"], "ok")
        with self.router.ledger.connect() as con:
            usd = con.execute("select usd from calls").fetchone()[0]
        # 400k uncached * 0.20 + 600k cached * 0.02 + 100k out * 1.00, per million.
        self.assertAlmostEqual(usd, 0.08 + 0.012 + 0.10)

    def test_missing_counts_hold_the_reservation(self):
        with mock.patch.object(OpenAIRouter, "post", return_value=reply({})):
            with self.assertRaises(ProviderError):
                self.router.call([{"role": "user", "content": "q"}], "direct", 50, None, [])

    def test_curl_receives_the_endpoint(self):
        ok = mock.Mock(returncode=0, stdout='{"x": 1}\n200', stderr="")
        for router, url in ((self.router, OPENAI_URL), (Router.__new__(Router), URL)):
            router.provider, router.tier, router.key = "P", None, "offline"
            with mock.patch("halo_eval.models.router.subprocess.run", return_value=ok) as run:
                router.post({"model": "m"})
            self.assertEqual(run.call_args[0][0][-1], url)


if __name__ == "__main__":
    unittest.main()
