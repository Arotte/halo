"""Exercise concurrent requests and crash recovery with simulated provider responses."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase, mock
import unittest
import json

from halo_eval.models.errors import (
    LEGACY_EMPTY_RESPONSE_502,
    MISSING_USAGE,
    BudgetStop,
    GenerationNotFound,
    ProviderError,
    Rejected,
)
from halo_eval.models.ledger import Ledger, unpacked
from halo_eval.models.router import Router


class TokenCounter:
    def chat_count(self, messages, tools):
        return 102


class BudgetLedgerTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "ledger.sqlite"
        # Every test request reserves exactly $0.000250 and a completed request costs $0.000100.
        self.limit = 0.000400
        self.router = self.new_worker()

    def new_worker(self):
        return Router(
            Ledger(self.path, self.limit),
            "offline",
            "thinkingmachines/inkling-2-mini",
            "DeepInfra",
            (1, 1),
            TokenCounter(),
            17,
            "low",
        )

    def call(self, worker, text, refs):
        return worker.call(
            [{"role": "user", "content": text}], "direct", 20, None, refs
        )

    def saved_calls(self):
        with closing(self.router.ledger.connect()) as con:
            return con.execute(
                "select state,reserve,usd from calls order by started"
            ).fetchall()

    def success(self):
        return {
            "id": "offline",
            "model": "thinkingmachines/inkling-2-mini",
            "provider": "DeepInfra",
            "choices": [
                {
                    "message": {"role": "assistant", "content": "Result"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 95, "completion_tokens": 5, "cost": 0.000100},
        }

    def test_concurrent_workers_share_one_request_and_one_cap_across_restart(self):
        active, second_started, release = Event(), Event(), Event()
        second = self.new_worker()

        def complete(_payload):
            active.set()
            self.assertTrue(release.wait(5))
            return self.success()

        def duplicate(refs):
            second_started.set()
            return self.call(second, "Shared input", refs)

        first_refs, second_refs = [], []
        with (
            mock.patch.object(Router, "post", side_effect=complete) as post,
            ThreadPoolExecutor(2) as pool,
        ):
            first = pool.submit(self.call, self.router, "Shared input", first_refs)
            self.assertTrue(active.wait(5))
            other = pool.submit(duplicate, second_refs)
            try:
                self.assertTrue(second_started.wait(5))
                with self.assertRaises(BudgetStop):
                    self.call(second, "Different input", [])
                self.assertEqual(self.saved_calls(), [("active", 0.000250, None)])
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5), other.result(timeout=5))
            self.assertEqual(post.call_count, 1)
            self.assertEqual(first_refs[0]["key"], second_refs[0]["key"])
            self.assertFalse(first_refs[0]["reused"])
            self.assertTrue(second_refs[0]["reused"])

        reopened = self.new_worker()
        with mock.patch.object(
            Router, "post", return_value=self.success()
        ) as resumed_post:
            reopened_refs = []
            self.assertEqual(
                self.call(reopened, "Shared input", reopened_refs)["content"], "Result"
            )
            self.assertTrue(reopened_refs[0]["reused"])
            self.assertEqual(resumed_post.call_count, 0)
            self.call(reopened, "Different input", [])
            with self.assertRaises(BudgetStop):
                self.call(reopened, "Third input", [])
            self.assertEqual(resumed_post.call_count, 1)
        self.assertEqual(self.saved_calls(), [("done", 0.000250, 0.000100)] * 2)
        with self.assertRaises(ValueError):
            Ledger(self.path, self.limit + 1)

    def test_rejection_releases_funds_and_timeout_holds_them_after_restart(self):
        # Patch the underlying command so the test also exercises Router.post's error classification.
        rejection = mock.Mock(
            returncode=0, stdout='{"error":"bad parameters"}\n400', stderr=""
        )
        timeout = mock.Mock(returncode=28, stdout="", stderr="Operation timed out")
        with mock.patch(
            "halo_eval.models.router.subprocess.run", side_effect=[rejection, timeout]
        ) as dispatch:
            with self.assertRaises(Rejected):
                self.call(self.router, "Rejected request", [])
            self.assertEqual(self.saved_calls(), [("rejected", 0.000250, None)])
            with self.assertRaisesRegex(ProviderError, "Unconfirmed request"):
                self.call(self.router, "Ambiguous request", [])
            self.assertEqual(dispatch.call_count, 2)

        reopened = self.new_worker()
        with mock.patch.object(
            Router, "post", side_effect=AssertionError("Duplicate dispatch")
        ):
            with self.assertRaisesRegex(ProviderError, "Unconfirmed request"):
                self.call(reopened, "Ambiguous request", [])
            with self.assertRaises(BudgetStop):
                self.call(reopened, "Different input", [])
        self.assertEqual(
            self.saved_calls(),
            [("rejected", 0.000250, None), ("unknown", 0.000250, None)],
        )

    def test_process_interruption_preserves_unconfirmed_active_request(self):
        # Abrupt termination after dispatch can leave a paid call without a response in the ledger.
        with mock.patch.object(Router, "post", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.call(self.router, "Active request", [])
        with closing(self.router.ledger.connect()) as con:
            con.execute("update calls set started=0")
        reopened = self.new_worker()
        with mock.patch.object(
            Router, "post", side_effect=AssertionError("Duplicate dispatch")
        ):
            with self.assertRaisesRegex(ProviderError, "Unresolved prior dispatch"):
                self.call(reopened, "Active request", [])
            with self.assertRaises(BudgetStop):
                self.call(reopened, "Different input", [])
        self.assertEqual(self.saved_calls(), [("active", 0.000250, None)])

    def test_concurrent_restarts_share_one_rate_limit_retry(self):
        exhausted = mock.Mock(
            returncode=0, stdout='{"error":"capacity"}\n429', stderr=""
        )
        declined_refs = []
        with (
            mock.patch("halo_eval.models.router.subprocess.run", return_value=exhausted) as transport,
            mock.patch("halo_eval.models.router.time.sleep"),
        ):
            with self.assertRaisesRegex(Rejected, "OpenRouter 429"):
                self.call(self.router, "Rate-limited input", declined_refs)
            self.assertEqual(transport.call_count, 5)
            with self.assertRaisesRegex(ProviderError, "OpenRouter 429"):
                self.call(self.router, "Rate-limited input", [])
            self.assertEqual(transport.call_count, 5)
        restarted = self.new_worker()
        concurrent = self.new_worker()
        active, release = Event(), Event()
        first_refs, other_refs = [], []

        def complete(_payload):
            active.set()
            self.assertTrue(release.wait(5))
            return self.success()

        with (
            mock.patch.object(Router, "post", side_effect=complete) as post,
            ThreadPoolExecutor(2) as pool,
        ):
            first = pool.submit(self.call, restarted, "Rate-limited input", first_refs)
            self.assertTrue(active.wait(5))
            other = pool.submit(self.call, concurrent, "Rate-limited input", other_refs)
            try:
                with self.assertRaises(BudgetStop):
                    self.call(concurrent, "Different input", [])
                self.assertEqual(
                    self.saved_calls(),
                    [("rejected", 0.000250, None), ("active", 0.000250, None)],
                )
            finally:
                release.set()
            self.assertEqual(first.result(timeout=5), other.result(timeout=5))
            self.assertEqual(post.call_count, 1)
            self.assertNotEqual(first_refs[0]["key"], declined_refs[0]["key"])
            self.assertEqual(first_refs[0]["key"], other_refs[0]["key"])
            self.assertTrue(other_refs[0]["reused"])
        with mock.patch.object(
            Router, "post", side_effect=AssertionError("Duplicate dispatch")
        ):
            self.assertEqual(
                self.call(self.new_worker(), "Rate-limited input", [])["content"],
                "Result",
            )
        self.assertEqual(
            self.saved_calls(),
            [("rejected", 0.000250, None), ("done", 0.000250, 0.000100)],
        )

    def test_failed_dns_retry_requires_another_restart_and_respects_credit_limit(self):
        dns_error = mock.Mock(returncode=6, stdout="", stderr="Could not resolve host")
        with (
            mock.patch("halo_eval.models.router.subprocess.run", return_value=dns_error) as transport,
            mock.patch("halo_eval.models.router.time.sleep"),
        ):
            with self.assertRaisesRegex(Rejected, "before dispatch"):
                self.call(self.router, "DNS failure", [])
            reopened = self.new_worker()
            with self.assertRaisesRegex(Rejected, "before dispatch"):
                self.call(reopened, "DNS failure", [])
            with self.assertRaisesRegex(ProviderError, "before dispatch"):
                self.call(reopened, "DNS failure", [])
            self.assertEqual(transport.call_count, 10)

        with mock.patch.object(Router, "post", return_value=self.success()) as post:
            reopened = self.new_worker()
            self.call(reopened, "A different request", [])
            self.call(reopened, "Another different request", [])
            with self.assertRaises(BudgetStop):
                self.call(reopened, "DNS failure", [])
            self.assertEqual(post.call_count, 2)
        self.assertEqual(
            [row[0] for row in self.saved_calls()],
            ["rejected", "rejected", "done", "done"],
        )

    def test_other_client_errors_stay_cached_after_restart(self):
        with mock.patch.object(
            Router, "post", side_effect=Rejected("OpenRouter 400: bad arguments")
        ):
            with self.assertRaises(Rejected):
                self.call(self.router, "Invalid request", [])
        with mock.patch.object(
            Router, "post", side_effect=AssertionError("Duplicate dispatch")
        ):
            with self.assertRaisesRegex(ProviderError, "OpenRouter 400"):
                self.call(self.new_worker(), "Invalid request", [])
        self.assertEqual(self.saved_calls(), [("rejected", 0.000250, None)])

    def test_reconciles_only_legacy_tls_handshake_timeout(self):
        legacy = (
            "Unconfirmed request, curl code 28: curl: (28) SSL connection timeout\n"
        )
        with mock.patch.object(Router, "post", side_effect=ProviderError(legacy)):
            with self.assertRaises(ProviderError):
                self.call(self.router, "Old client TLS failure", [])
        self.assertEqual(self.saved_calls()[0][0], "unknown")
        reopened = self.new_worker()
        self.assertEqual(self.saved_calls()[0][0], "rejected")
        with mock.patch.object(Router, "post", return_value=self.success()) as post:
            self.call(reopened, "Old client TLS failure", [])
            self.assertEqual(post.call_count, 1)
        self.assertEqual(
            self.saved_calls(),
            [("rejected", 0.000250, None), ("done", 0.000250, 0.000100)],
        )

        # A read timeout can occur after the server accepted and billed a request.
        read_timeout = "Unconfirmed request, curl code 28: curl: (28) Operation timed out after 180000 milliseconds\n"
        with mock.patch.object(Router, "post", side_effect=ProviderError(read_timeout)):
            with self.assertRaises(ProviderError):
                self.call(reopened, "Unconfirmed provider completion", [])
        with mock.patch.object(
            Router, "post", side_effect=AssertionError("Duplicate dispatch")
        ):
            with self.assertRaisesRegex(ProviderError, "Operation timed out"):
                self.call(self.new_worker(), "Unconfirmed provider completion", [])
        self.assertEqual(self.saved_calls()[-1], ("unknown", 0.000250, None))

    def test_new_tls_handshake_timeout_is_confirmed_unbilled(self):
        tls_timeout = mock.Mock(
            returncode=28, stdout="", stderr="curl: (28) SSL connection timeout\n"
        )
        with (
            mock.patch("halo_eval.models.router.subprocess.run", return_value=tls_timeout) as dispatch,
            mock.patch("halo_eval.models.router.time.sleep"),
        ):
            with self.assertRaisesRegex(Rejected, "TLS handshake"):
                self.call(self.router, "TLS failure", [])
            self.assertEqual(dispatch.call_count, 5)
        with mock.patch.object(Router, "post", return_value=self.success()):
            self.call(self.new_worker(), "TLS failure", [])
        self.assertEqual(
            self.saved_calls(),
            [("rejected", 0.000250, None), ("done", 0.000250, 0.000100)],
        )

    def test_exact_502_rejected_and_generic_or_mismatched_502_held(self):
        for message, code, expected in [
            ("Provider returned an empty response", 502, Rejected),
            ("Provider returned an empty response", 500, ProviderError),
            ("Proxy timeout", 502, ProviderError),
        ]:
            body = {
                "error": {
                    "message": message,
                    "code": code,
                    "metadata": {"provider_name": "DeepInfra"},
                }
            }
            transport = mock.Mock(
                returncode=0, stdout=json.dumps(body) + "\n502", stderr=""
            )
            with mock.patch("halo_eval.models.router.subprocess.run", return_value=transport):
                with self.assertRaises(ProviderError) as ctx:
                    self.router.post({})
            self.assertIs(type(ctx.exception), expected)

    def test_migrate_only_proven_legacy_502(self):
        ledger = self.router.ledger
        payload = {
            "model": "google/gemini-2.5-flash-lite",
            "provider": {"only": ["google-ai-studio/flex"]},
        }
        for key, error in [
            ("proven", LEGACY_EMPTY_RESPONSE_502),
            ("generic", LEGACY_EMPTY_RESPONSE_502.replace("empty response", "error")),
        ]:
            ledger.reserve(key, payload, "root", 0.0001)
            ledger.finish(key, "unknown", error=error)
        reopened = self.new_worker().ledger
        self.assertEqual(
            [row[0] for row in self.saved_calls()], ["rejected", "unknown"]
        )
        key, _ = reopened.reserve("proven", payload, "root", 0.0001)
        self.assertEqual(key, "proven:retry:1")

    def test_unknown_legacy_usage_can_be_replaced_once_with_own_hold(self):
        ledger = self.router.ledger
        payload = {"model": "test", "provider": {"only": ["DeepInfra"]}}
        ledger.reserve("lost", payload, "root", 0.00018)
        ledger.finish("lost", "unknown", error=MISSING_USAGE)
        with self.assertRaises(ProviderError):
            ledger.reserve("lost", payload, "root", 0.00018)
        ledger.allow_one_legacy_replacement("lost")
        with self.assertRaises(BudgetStop):
            ledger.reserve("lost", payload, "root", 0.00025)
        key, _ = ledger.reserve("lost", payload, "root", 0.00018)
        ledger.finish(key, "unknown", error="Ambiguous dispatch")
        with self.assertRaises(ProviderError):
            ledger.reserve("lost", payload, "root", 0.00018)
        self.assertEqual(
            self.saved_calls(), [("unknown", 0.00018, None), ("unknown", 0.00018, None)]
        )

    def test_incomplete_raw_receipt_recovered_by_get_without_repeat(self):
        response = self.success()
        del response["usage"]
        with (
            mock.patch.object(Router, "post", return_value=response),
            mock.patch.object(
                Router, "generation", side_effect=ProviderError("not yet indexed")
            ),
        ):
            with self.assertRaisesRegex(ProviderError, "not yet indexed"):
                self.call(self.router, "Delayed receipt", [])
        self.assertEqual(self.saved_calls(), [("unknown", 0.00025, None)])
        with closing(self.router.ledger.connect()) as c:
            key, blob = c.execute(
                "select call_key,raw from generation_receipts"
            ).fetchone()
            self.assertEqual(unpacked(blob), response)
        with self.assertRaises(ValueError):
            self.router.ledger.allow_one_legacy_replacement(key)
        metadata = {
            "id": "offline",
            "provider_name": "DeepInfra",
            "model": response["model"],
            "total_cost": 0.00011,
            "native_tokens_prompt": 91,
        }
        refs = []
        with (
            mock.patch.object(
                Router, "post", side_effect=AssertionError("duplicate POST")
            ),
            mock.patch.object(Router, "generation", return_value=metadata) as get,
        ):
            self.assertEqual(
                self.call(self.new_worker(), "Delayed receipt", refs)["content"],
                "Result",
            )
            get.assert_called_once_with("offline")
        self.assertTrue(refs[0]["reused"])
        self.assertEqual(self.saved_calls(), [("done", 0.00025, 0.00011)])

    def test_mismatched_metadata_preserves_unknown(self):
        response = self.success()
        response["usage"] = {}
        data = {
            "id": "different",
            "total_cost": 0,
            "provider_name": "DeepInfra",
            "model": response["model"],
        }
        with (
            mock.patch.object(Router, "post", return_value=response),
            mock.patch.object(Router, "generation", return_value=data),
        ):
            with self.assertRaisesRegex(ProviderError, "mismatched"):
                self.call(self.router, "Different generation", [])
        self.assertEqual(self.saved_calls(), [("unknown", 0.00025, None)])

    def test_malformed_model_function_response_keeps_evidence_and_rescores_without_post(
        self,
    ):
        router = Router(
            self.router.ledger,
            "test",
            "google/gemini-2.5-flash-lite",
            "Google AI Studio",
            (1, 1),
            TokenCounter(),
            17,
            None,
        )
        payload = {
            "model": router.model,
            "provider": {"only": ["Google AI Studio"]},
            "messages": [{"role": "user", "content": "Call a function."}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }
        key, _ = router.ledger.reserve("malformed", payload, "rlm_root", 0.0001)
        raw = {
            "model": router.model,
            "provider": router.provider,
            "id": "gen-offline",
            "choices": [
                {
                    "finish_reason": "error",
                    "native_finish_reason": "MALFORMED_FUNCTION_CALL",
                    "message": {"role": "assistant", "content": None},
                }
            ],
        }
        router.ledger.save_receipt(key, raw, "missing usage")
        with mock.patch.object(
            router, "generation", side_effect=GenerationNotFound("typed 404")
        ):
            result = router.resolve_receipt(key, raw, "rlm_root")
        self.assertEqual(result["_response_status"], "invalid_tool_envelope")
        self.assertEqual(result["_native_finish_reason"], "MALFORMED_FUNCTION_CALL")
        self.assertEqual(self.saved_calls(), [("done", 0.0001, 0.0)])
        _, cached = router.ledger.reserve("malformed", payload, "rlm_root", 0.0001)
        router.validate(cached)
        self.assertEqual(
            cached["usage"]["cost_source"], "openrouter_zero_completion_insurance"
        )
        with closing(router.ledger.connect()) as c:
            self.assertEqual(
                unpacked(
                    c.execute("select raw from generation_receipts").fetchone()[0]
                ),
                raw,
            )
        meta = {
            "id": raw["id"],
            "model": router.model,
            "provider_name": router.provider,
            "total_cost": 0.00002,
        }
        with mock.patch.object(router, "generation", return_value=meta):
            router.resolve_receipt(key, raw, "rlm_root")
        # A concurrent earlier 404 cannot replace a subsequently verified amount.
        with mock.patch.object(
            router, "generation", side_effect=GenerationNotFound("typed 404")
        ):
            router.resolve_receipt(key, raw, "rlm_root")
        self.assertEqual(self.saved_calls(), [("done", 0.0001, 0.00002)])

    def test_generic_error_and_auxiliary_tools_remain_unclassified(self):
        router = Router(
            self.router.ledger,
            "test",
            "google/gemini-2.5-flash-lite",
            "Google AI Studio",
            (1, 1),
            TokenCounter(),
            17,
            None,
        )
        payload = {
            "model": router.model,
            "provider": {"only": [router.provider]},
            "messages": [{"role": "user", "content": "Text"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
        }
        for key, native, extra in [
            ("ordinary", "OTHER", {}),
            ("server", "MALFORMED_FUNCTION_CALL", {"plugins": [{"id": "web"}]}),
        ]:
            raw = {
                "model": router.model,
                "provider": router.provider,
                "id": "gen-" + key,
                "choices": [
                    {
                        "finish_reason": "error",
                        "native_finish_reason": native,
                        "message": {"role": "assistant", "content": None},
                    }
                ],
            }
            router.ledger.reserve(key, dict(payload, **extra), "direct", 0.0001)
            router.ledger.save_receipt(key, raw, "usage missing")
            with mock.patch.object(
                router, "generation", side_effect=GenerationNotFound("typed 404")
            ):
                with self.assertRaises(GenerationNotFound):
                    router.resolve_receipt(key, raw, "direct")
        self.assertEqual([r[0] for r in self.saved_calls()], ["unknown", "unknown"])

    def test_recitation_block_returns_empty_score_for_fresh_and_cached_responses(self):
        model = "google/gemini-2.5-flash-lite"
        router = Router(
            self.router.ledger,
            "test",
            model,
            "Google AI Studio",
            (0.05, 0.2),
            None,
            17,
            None,
            service_tier="flex",
        )
        raw = {
            "id": "gen-recitation",
            "provider": "Google AI Studio",
            "model": model,
            "service_tier": "flex",
            "choices": [
                {
                    "finish_reason": "error",
                    "native_finish_reason": "RECITATION",
                    "message": {
                        "role": "assistant",
                        "content": "Private provider block details",
                    },
                }
            ],
            "usage": {"cost": 0, "completion_tokens": 0},
        }
        refs = []

        def call():
            return router.call(
                [{"role": "user", "content": "test question"}],
                "rlm_root",
                100,
                None,
                refs,
            )

        with mock.patch.object(router, "post", return_value=raw) as post:
            fresh = call()
            cached = call()
            self.assertEqual(fresh, cached)
            self.assertEqual(
                fresh,
                {
                    "role": "assistant",
                    "content": "",
                    "_response_status": "provider_content_block",
                    "_native_finish_reason": "RECITATION",
                },
            )
            self.assertEqual(post.call_count, 1)
        self.assertTrue(refs[-1]["reused"])
        with closing(router.ledger.connect()) as c:
            row = c.execute(
                "select c.state,c.usd,c.answer,r.raw from calls c join generation_receipts r on r.call_key=c.key"
            ).fetchone()
        self.assertEqual(row[:2], ("done", 0))
        self.assertEqual(unpacked(row[3]), raw)
        saved = unpacked(row[2])
        for updates in (
            {"native_finish": "OTHER"},
            {"provider": "Different"},
            {"usage": {"cost": 0.03, "completion_tokens": 0}},
        ):
            with self.assertRaises(ProviderError):
                router.scored_message(dict(saved, **updates))


if __name__ == "__main__":
    unittest.main()
