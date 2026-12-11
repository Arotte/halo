import json
import tempfile
import unittest
from pathlib import Path

from halo_eval.agent import Console, InvalidAction
from halo_eval.methods import run_method
from halo_eval.models.ledger import Ledger
from halo_eval.models.router import Router, google_tool_schema


class Tokens:
    """Count characters as tokens so the test can force a window boundary."""

    def count(self, s):
        return len(s)

    def chunks(self, s, limit):
        return [s[i : i + limit] for i in range(0, len(s), limit)]

    def chat_count(self, messages, tools=None):
        return (
            sum(len(m.get("content") or "") for m in messages)
            + 24 * len(messages)
            + (120 if tools else 0)
        )


class ReadingTest(unittest.TestCase):
    def setUp(self):
        self.tok = Tokens()
        self.item = {
            "context": "[Document F-444]\nBefore dinner. The menu includes a pear.",
            "system": "Return the answer.",
            "question": "Which fruit is listed?",
        }

    def test_fixed_split_notes_only_and_header(self):
        self.item["context"] = "[Document F-444]\n" + "w" * 8180 + "\nBuried text"
        roles = []
        notes = ["first note", "second note", "pear"]

        def ask(msgs, *, role, max_tokens):
            roles.append(role)
            if len(roles) == 2:
                self.assertIn("Document open at chunk start: F-444", msgs[1]["content"])
            if role == "reduce":
                for n in notes[:2]:
                    self.assertIn(n, msgs[1]["content"])
                self.assertNotIn("Buried text", msgs[1]["content"])
            return {"content": notes[len(roles) - 1]}

        answer, tr = run_method("fixed", self.item, ask, self.tok)
        self.assertEqual(
            [answer, tr["map_calls"], roles], ["pear", 2, ["map", "map", "reduce"]]
        )

    def test_router_uses_direct_for_a_fitting_input(self):
        def ask(msgs, *, role, max_tokens):
            self.assertEqual(role, "direct")
            self.assertIn("pear", msgs[1]["content"])
            return {"content": "pear"}

        self.assertEqual(
            run_method("rlm", self.item, ask, self.tok)[1]["route"], "direct"
        )

    def test_real_model_decisions_drive_reader_and_final(self):
        self.item["context"] = "x" * 33000 + "[Document K-55] The menu includes a pear."
        sequence = iter(
            [
                ("a", 'p=search("menu")[0]\nprint(doc[p:p+21])'),
                ("b", 'r=llm_query("Which fruit?", p, p+21)\nprint(r)'),
                ("c", 'FINAL({"fruit":"pear","absent":null})'),
            ]
        )
        roles = []

        def ask(msgs, *, role, tools=None, max_tokens=None):
            roles.append(role)
            if role == "rlm_reader":
                self.assertNotIn("xxxxx", msgs[-1]["content"])
                self.assertIn("pear", msgs[-1]["content"])
                self.assertIsNone(tools)
                return {"content": "pear"}
            if len(roles) == 1:
                self.assertNotIn("menu includes", msgs[-1]["content"])
            uid, code = next(sequence)
            return {
                "content": None,
                "tool_calls": [
                    {
                        "id": uid,
                        "type": "function",
                        "function": {
                            "name": "python_console",
                            "arguments": json.dumps({"code": code}),
                        },
                    }
                ],
            }

        answer, tr = run_method("rlm", self.item, ask, self.tok)
        self.assertEqual(json.loads(answer), {"fruit": "pear", "absent": None})
        self.assertEqual(roles, ["rlm_root", "rlm_root", "rlm_reader", "rlm_root"])
        self.assertEqual(tr["reader_calls"], 1)
        self.assertEqual(tr["root_calls"], 3)
        self.assertLess(tr["coverage"], 0.02)
        self.assertEqual(tr["events"][-1]["action"], "reader")

    def test_console_limits_and_transport(self):
        def ask(*args, **kw):
            raise OSError("transport")

        c = Console(self.item, ask, self.tok)
        for code in [
            "import os",
            "open('keys')",
            "doc.__dict__",
            "while True: pass",
            "list(range(400))",
            "exec('x=2')",
            "[i for i in range(5)]",
            "doc=1",
        ]:
            with self.subTest(code=code), self.assertRaises(InvalidAction):
                c.execute(code)
        with self.assertRaises(OSError):
            c.execute("llm_query('Q',0,12)")
        c.execute("for p in search('menu'):\n print(doc[p:p+20])")
        self.assertIn("pear", c.out)

    def test_console_accepts_common_root_habits(self):
        c = Console(self.item, lambda *a, **k: {"content": "pear"}, self.tok)
        c.execute("import re\nimport json, math\nprint(len(doc))")
        self.assertIn(str(len(self.item["context"])), c.out)
        with self.assertRaises(InvalidAction) as e:
            c.execute("re.search('pear', 'x')")
        self.assertIn("search('literal')", str(e.exception))
        with self.assertRaises(InvalidAction) as e:
            c.execute("from os import path")
        c.execute("r = llm_query(question='Fruit?', start=0, end=20)\nprint(r)")
        self.assertEqual(c.readers, 1)
        with self.assertRaises(InvalidAction):
            c.execute("FINAL(result='pear')")
        c.execute("FINAL(answer={'fruit': 'pear'})")
        self.assertEqual(json.loads(c.final), {"fruit": "pear"})

    def test_console_text_methods_lists_and_hints(self):
        c = Console(self.item, lambda *a, **k: {"content": "x"}, self.tok)
        c.execute("t = doc[0:16].lower().replace('document', 'doc')\nprint(t)")
        self.assertIn("[doc f-444]", c.out)
        c.execute("xs = []\nfor p in search('menu'):\n xs = xs + [p]\nprint(xs)")
        self.assertIn(str(self.item["context"].index("menu")), c.out)
        for code, hint in [
            ("xs.append(1)", "items + [x]"),
            ("while True:\n x = 1", "range"),
            ("doc[0:5].replace('a')", "Invalid arguments"),
        ]:
            with self.subTest(code=code), self.assertRaises(InvalidAction) as e:
                c.execute(code)
            self.assertIn(hint, str(e.exception))

    def test_last_turns_push_for_final(self):
        self.item.update(force_rlm=True)
        seen = []

        def ask(msgs, *, role, tools=None, max_tokens=None):
            seen.append(msgs[-1]["content"] if msgs[-1]["role"] == "tool" else "")
            return {
                "content": None,
                "tool_calls": [
                    {
                        "id": str(len(seen)),
                        "type": "function",
                        "function": {
                            "name": "python_console",
                            "arguments": json.dumps({"code": "print(len(doc))"}),
                        },
                    }
                ],
            }

        run_method("rlm", self.item, ask, self.tok)
        self.assertIn("Submit FINAL now", seen[-1])
        self.assertNotIn("Submit FINAL now", seen[2])

    def test_final_conforms_to_schema_when_enabled(self):
        item = dict(self.item, schema={"document_id": "id", "value": "integer"})
        c = Console(item, lambda *a, **k: {"content": "x"}, self.tok)
        c.execute("FINAL({'document_id': 'Z-1', 'value': '6'})")
        self.assertEqual(json.loads(c.final), {"document_id": "Z-1", "value": 6})
        c = Console(item, lambda *a, **k: {"content": "x"}, self.tok)
        c.execute("FINAL('{\"document_id\": \"Z-1\", \"value\": \"six\"}')")
        self.assertEqual(json.loads(c.final)["value"], "six")
        fees = dict(self.item, schema=[{"item": "fee name", "usd": "integer"}])
        c = Console(fees, lambda *a, **k: {"content": "x"}, self.tok)
        c.execute("FINAL({'item': 'Late fee', 'usd': '$1,250'})")
        self.assertEqual(json.loads(c.final), [{"item": "Late fee", "usd": 1250}])
        plain = Console(self.item, lambda *a, **k: {"content": "x"}, self.tok)
        plain.execute("FINAL({'value': '6'})")
        self.assertEqual(json.loads(plain.final), {"value": "6"})

    def test_smaller_window_limits_root_and_reader(self):
        self.item.update(
            context="[Document A-1] " + "z" * 9000 + " pear",
            window=8192,
            reader_tokens=1024,
            max_tokens=2048,
        )
        routes = []

        def ask(msgs, *, role, tools=None, max_tokens=None):
            routes.append(role)
            code = "r = llm_query('Fruit?', 0, 7500)\nprint(r)"
            return {
                "content": None,
                "tool_calls": [
                    {
                        "id": str(len(routes)),
                        "type": "function",
                        "function": {
                            "name": "python_console",
                            "arguments": json.dumps({"code": code}),
                        },
                    }
                ],
            }

        _, tr = run_method("rlm", self.item, ask, self.tok)
        self.assertEqual(tr["route"], "rlm")
        self.assertEqual(tr["reader_calls"], 0)
        self.assertIn("7168 tokens", tr["turns"][0]["actions"][0]["error"])
        self.assertLessEqual(max(t["prompt_tokens"] for t in tr["turns"]) + 2048, 8192)

    def test_direct_and_truncated_answers_conform_when_enabled(self):
        item = dict(self.item, schema={"document_id": "id", "value": "integer"})
        fenced = '```json\n{"document_id": "Y-1", "value": "18"}\n```'
        for method, reply in (("direct", fenced), ("truncated", '{"value": "18"}')):
            answer, tr = run_method(
                method, item, lambda *a, **k: {"content": reply}, self.tok
            )
            self.assertEqual(json.loads(answer)["value"], 18)
            self.assertEqual(tr["conform_events"][0]["field"], "value")
        answer, tr = run_method(
            "direct", item, lambda *a, **k: {"content": "not json"}, self.tok
        )
        self.assertEqual(answer, "not json")
        plain, _ = run_method(
            "direct", self.item, lambda *a, **k: {"content": '{"value": "18"}'}, self.tok
        )
        self.assertEqual(json.loads(plain)["value"], "18")

    def test_truncated_keeps_start_inside_window(self):
        self.item.update(
            context="[Document A-1] pear " + "y" * 40000 + " plum", max_tokens=1024
        )
        sent = []

        def ask(msgs, *, role, max_tokens):
            sent.append(msgs)
            return {"content": "pear"}

        answer, tr = run_method("truncated", self.item, ask, self.tok)
        size = self.tok.chat_count(sent[0])
        self.assertLessEqual(size + 1024, 32768)
        self.assertEqual([answer, tr["route"]], ["pear", "truncated"])
        self.assertNotIn("plum", sent[0][1]["content"])
        self.assertIn("truncated here", sent[0][1]["content"])
        self.assertTrue(sent[0][1]["content"].endswith(self.item["question"]))
        self.assertLess(tr["coverage"], 1.0)
        short = dict(self.item, context="[Document A-1] pear")
        self.assertEqual(run_method("truncated", short, ask, self.tok)[1]["route"], "direct")

    def test_configured_reader_limits(self):
        self.item.update(context="[Document F-1]\n" + "w" * 9000, map_tokens=2048)
        limits = []

        def ask(msgs, *, role, max_tokens):
            limits.append((role, max_tokens))
            return {"content": "note"}

        run_method("fixed", self.item, ask, self.tok)
        self.assertEqual(limits[0], ("map", 2048))

    def test_cap_and_no_answer(self):
        self.item.update(force_rlm=True, max_tokens=1024)
        answer, tr = run_method(
            "rlm", self.item, lambda *a, **k: {"content": "can't do it"}, self.tok
        )
        self.assertEqual(
            (answer, tr["status"], tr["root_calls"]), ("", "turn_limit", 10)
        )
        self.item["question"] = "large" * 9000

        def never(*a, **kw):
            self.fail("over-cap request")

        self.assertEqual(
            run_method("rlm", self.item, never, self.tok)[1]["status"],
            "root_context_limit",
        )

    def test_large_result_is_bounded(self):
        c = Console(self.item, None, self.tok)
        c.execute('x="' + "a" * 6000 + '"; y=[x,x,x,x,x,x,x,x,x,x]')
        c.execute("print(y)")
        self.assertLessEqual(len(c.out), 4800)
        with self.assertRaises(InvalidAction):
            c.execute("FINAL(y)")

    def test_verbatim_slice_in_final_answer_and_search_limit(self):
        c = Console(self.item, None, self.tok)
        c.execute("p=search('pear')[0]\nFINAL([{'quote':doc[p:p+4]}])")
        self.assertEqual(json.loads(c.final), [{"quote": "pear"}])
        c = Console(self.item, None, self.tok)
        c.execute(
            "p=search('pear')[0]\nFINAL({'label':'Entailment','evidence':[doc[p:p+4]]})"
        )
        self.assertEqual(
            json.loads(c.final), {"label": "Entailment", "evidence": ["pear"]}
        )
        c = Console(self.item, None, self.tok)
        c.execute("for i in range(48):\n p=doc.find('pear')")
        with self.assertRaisesRegex(InvalidAction, "Search limit"):
            c.execute("search('pear')")

    def test_nested_values_remain_bounded(self):
        c = Console(self.item, None, self.tok)
        with self.assertRaisesRegex(InvalidAction, "Container is too large"):
            c.execute("q=[1,2]\nfor j in range(40):\n q=[q,q,q,q]")

    def test_unreplayable_call_stops_before_followup(self):
        self.item["force_rlm"] = True
        for malformed in ([{}], {"id": "c"}):
            with self.subTest(malformed=malformed):
                _, trace = run_method(
                    "rlm",
                    self.item,
                    lambda *a, **k: {"tool_calls": malformed},
                    self.tok,
                )
                self.assertEqual(
                    (trace["status"], trace["root_calls"]), ("invalid_tool_envelope", 1)
                )
        for raw in ("null", "[]", "{broken}", None):
            call = {
                "id": "c",
                "type": "function",
                "function": {"name": "python_console", "arguments": raw},
            }
            _, trace = run_method(
                "rlm", self.item, lambda *a, **k: {"tool_calls": [call]}, self.tok
            )
            self.assertEqual(
                (trace["status"], trace["root_calls"]), ("invalid_tool_envelope", 1)
            )

    def test_google_replays_ordered_calls_and_metadata_from_cache(self):
        detail = [
            {"type": "reasoning.encrypted", "data": "ciphertext-fixture", "index": 0}
        ]
        extra = {"google": {"thought_signature": "signed-call-fixture"}}
        item = {**self.item, "force_rlm": True}
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder) / "ledger.sqlite", 1)
            router = Router(
                ledger,
                "offline",
                "google/gemini-2.5-flash-lite",
                "Google AI Studio",
                (0.05, 0.2),
                self.tok,
                17,
                None,
                service_tier="flex",
            )

            def api(payload):
                self.assertEqual(payload["service_tier"], "flex")
                self.assertEqual(payload["provider"]["only"], ["google-ai-studio/flex"])
                history = payload["messages"]
                if len(history) == 2:
                    calls = [
                        {
                            "id": str(i),
                            "type": "function",
                            "function": {
                                "name": "python_console",
                                "arguments": json.dumps({"code": code}),
                            },
                        }
                        for i, code in enumerate(("p=2", "print(p)"))
                    ]
                    calls[0]["extra_content"] = extra
                    msg = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": calls,
                        "reasoning_details": detail,
                    }
                else:
                    prior = history[-3]
                    self.assertEqual(prior["reasoning_details"], detail)
                    self.assertEqual(prior["tool_calls"][0]["extra_content"], extra)
                    self.assertEqual(
                        [m["tool_call_id"] for m in history[-2:]], ["0", "1"]
                    )
                    msg = {"role": "assistant", "content": "FINAL('fruit')"}
                return {
                    "provider": router.provider,
                    "model": router.model,
                    "service_tier": "flex",
                    "usage": {"cost": 0},
                    "choices": [{"finish_reason": "stop", "message": msg}],
                }

            router.post = api

            def ask(msgs, *, role, tools=None, max_tokens):
                return router.call(msgs, role, max_tokens, tools, [])

            answer, trace = run_method("rlm", item, ask, self.tok)
            self.assertEqual(answer, "fruit")
            self.assertNotIn("ciphertext-fixture", json.dumps(trace))
            self.assertNotIn("signed-call-fixture", json.dumps(trace))
            router.post = lambda payload: self.fail("dispatch on cache replay")
            self.assertEqual(run_method("rlm", item, ask, self.tok)[0], answer)

    def test_google_optional_parameters_keep_their_names_and_required_rules(self):
        prop = {
            "type": "array",
            "items": {"type": "integer", "optional": True},
            "optional": True,
        }
        schema = {"type": "object", "properties": {"optional": prop}, "required": []}
        cleaned = google_tool_schema(schema)
        self.assertEqual(
            cleaned,
            {
                "type": "object",
                "properties": {
                    "optional": {"type": "array", "items": {"type": "integer"}}
                },
                "required": [],
            },
        )
        self.assertTrue(prop["optional"])

    def test_provider_reported_malformed_action_is_scored_once(self):
        item = {**self.item, "force_rlm": True}

        def ask(*args, **kwargs):
            return {
                "_response_status": "invalid_tool_envelope",
                "_native_finish_reason": "MALFORMED_FUNCTION_CALL",
            }

        answer, trace = run_method("rlm", item, ask, self.tok, text_followups=True)
        self.assertEqual(
            (answer, trace["status"], trace["root_calls"]),
            ("", "invalid_tool_envelope", 1),
        )
        self.assertEqual(
            trace["turns"][0]["native_finish_reason"], "MALFORMED_FUNCTION_CALL"
        )

    def test_provider_content_block_ends_an_existing_trajectory(self):
        replies = iter(
            [
                {"content": "print(doc[0:12])"},
                {
                    "content": "",
                    "_response_status": "provider_content_block",
                    "_native_finish_reason": "RECITATION",
                },
            ]
        )

        def ask(*args, **kwargs):
            return next(replies)

        item = {**self.item, "force_rlm": True}
        answer, trace = run_method("rlm", item, ask, self.tok, text_followups=True)
        self.assertEqual(
            (answer, trace["status"], trace["root_calls"]),
            ("", "provider_content_block", 2),
        )
        self.assertEqual(trace["turns"][-1]["native_finish_reason"], "RECITATION")
        self.assertIn([0, 12], trace["observed_ranges"])

    def test_gemini_text_turns_replay_the_same_console(self):
        self.item["force_rlm"] = True
        roles = []

        def ask(messages, *, role, tools=None, max_tokens):
            roles.append(role)
            if role == "rlm_reader":
                self.assertIn("pear", messages[-1]["content"])
                return {"content": "pear"}
            if len(roles) == 1:
                self.assertTrue(tools)
                return {
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "initial",
                            "type": "function",
                            "function": {
                                "name": "python_console",
                                "arguments": json.dumps(
                                    {"code": "i=search('pear')[0]\nprint(doc[i:i+4])"}
                                ),
                            },
                        }
                    ],
                }
            self.assertIsNone(tools)
            self.assertTrue(all("tool_calls" not in m for m in messages))
            if len(roles) == 2:
                self.assertIn("Console output:\npear", messages[-1]["content"])
                return {
                    "content": "```python\nr=llm_query('What is shown?', i, i+4)\nprint(r)\n```"
                }
            return {"content": "```python\nFINAL(r)\n```"}

        ans, trace = run_method("rlm", self.item, ask, self.tok, text_followups=True)
        self.assertEqual(
            (ans, trace["console_protocol"], trace["root_calls"]),
            ("pear", "native_first_text_followups_v1", 3),
        )


if __name__ == "__main__":
    unittest.main()
