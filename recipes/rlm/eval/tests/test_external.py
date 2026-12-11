"""Offline regression tests for frozen input adapters and reference scorers."""

import json
import os
import unittest
from pathlib import Path

from halo_eval.datasets.external import (
    SUITES,
    WITHHELD,
    _rows,
    direct_response,
    external_items,
    score_external,
)
from halo_eval.paths import EVAL_ROOT, external_dir
from halo_eval.scoring.external import bfcl, ifeval, measure, span_counts

ROOT = Path(os.environ.get("HALO_EVAL_ROOT", EVAL_ROOT))
HAS_DATA = (external_dir(ROOT) / "manifest.json").exists()


class TestMetrics(unittest.TestCase):
    def test_spans_use_one_to_one_matching(self):
        self.assertEqual(
            span_counts("aba aba", ["aba", "aba", "b"], [(0, 3), (4, 7)]), (2, 1, 0)
        )
        self.assertEqual(span_counts("abcdef", ["abc"], [(0, 6)]), (1, 0, 0))
        self.assertEqual(span_counts("abcdef", ["ab"], [(0, 6)]), (0, 1, 1))

    def test_pair_order_and_duplicate(self):
        result = measure(
            "oolong_pairs",
            {},
            {"pairs": ["(12, 19)", "(20, 40)"]},
            "(19, 12)\n(12, 19)",
            True,
        )
        self.assertEqual(result["precision"], 1)
        self.assertEqual(result["recall"], 0.5)
        self.assertAlmostEqual(result["f1"], 2 / 3)

    def test_gsm8k_rejects_partial_final_numbers(self):
        for text in ("#### 1/2", "#### 12,34", "The result is 1/2."):
            self.assertEqual(
                measure("gsm8k", {}, {"numeric_answer": "2"}, text, True)["score"], 0
            )
        self.assertEqual(
            measure("gsm8k", {}, {"numeric_answer": "1200"}, "#### $1,200", True)[
                "score"
            ],
            1,
        )

    def test_oolong_official_numeric_closeness(self):
        gold = {
            "answers": [10],
            "answer_type": "ANSWER_TYPE.NUMERIC",
            "id": "x",
            "context_window_id": 1,
        }
        self.assertEqual(
            measure("oolong_trec_coarse", {}, gold, "Answer: 8", True)["score"], 0.75**2
        )

    def test_native_calls_use_original_names_and_types(self):
        tool = {
            "name": "math.f",
            "parameters": {"properties": {"x": {"type": "integer"}}, "required": ["x"]},
        }
        row = {"tools": [tool]}
        gold = {
            "category": "simple",
            "language": "Python",
            "ground_truth": [{"math.f": {"x": [2]}}],
        }
        item = {"suite": "bfcl", "tool_name_map": {"math_f": "math.f"}}

        def decode(args):
            return direct_response(
                item,
                {"tool_calls": [{"function": {"name": "math_f", "arguments": args}}]},
            )

        self.assertTrue(bfcl(row, gold, decode('{"x":2}')))
        self.assertFalse(bfcl(row, gold, decode('{"x":"2"}')))
        self.assertFalse(
            bfcl(row, gold, direct_response(item, {"content": "math.f(x=2)"}))
        )
        self.assertEqual(decode("invalid"), "")

    def test_ifeval_executes_strict_and_loose(self):
        row = {"id": "ifeval/1", "prompt": "Answer using JSON."}
        gold = {
            "instruction_id_list": ["detectable_format:json_format"],
            "kwargs": [{}],
        }
        try:
            good = ifeval(row, gold, '{"answer":42}')
        except ImportError as exc:
            self.skipTest(str(exc))
        self.assertEqual(good["strict_prompts"], 1)
        self.assertEqual(
            ifeval(row, gold, "Here is my answer:\n{}")["loose_prompts"], 1
        )
        self.assertEqual(ifeval(row, gold, "plain text")["strict_prompts"], 0)


@unittest.skipUnless(
    HAS_DATA, "Set HALO_EVAL_ROOT to the eval directory to check the frozen data"
)
class TestFrozenInputs(unittest.TestCase):
    def test_model_view_and_safety(self):
        count, withheld = 0, set()
        for row in external_items(ROOT):
            count += 1
            self.assertNotIn("gold", row)
            self.assertNotIn("ground_truth", row)
            if row.get("skip_reason"):
                self.assertEqual(row["question"] + row["context"], "")
                withheld.add(row["id"])
        self.assertEqual(count, 1670)
        self.assertEqual(withheld, set(WITHHELD))

    def test_reference_scores(self):
        """Decode deterministic reference outputs for all nine answer-key suites."""
        for suite in SUITES:
            if suite == "ifeval":
                continue
            with self.subTest(suite=suite):
                predictions = {}
                golds = {r["id"]: r for r in _rows(ROOT, suite, "gold")}
                for row in _rows(ROOT, suite, "inputs"):
                    uid = row["id"]
                    if uid not in WITHHELD:
                        predictions[uid] = oracle(suite, row, golds[uid])
                result = score_external(ROOT, suite, predictions)
                self.assertEqual(result["score"], 1)
                self.assertEqual(result["missing"], 0)
                self.assertEqual(result["answered"], len(predictions))
                self.assertEqual(
                    result["planned"] - result["eligible"], result["withheld"]
                )

    def test_partial_sample(self):
        one = next(_rows(ROOT, "mmlu_pro", "gold"))
        result = score_external(ROOT, "mmlu_pro", {one["id"]: one["answer"]})
        self.assertEqual(
            (result["eligible"], result["answered"], result["missing"]), (299, 1, 298)
        )
        self.assertEqual(result["observed_score"], 1)
        self.assertEqual(result["score"], 1 / 299)


def bfcl_choice(options):
    value = next(x for x in options if x != "")
    if isinstance(value, dict):
        return {
            k: bfcl_choice(vs) for k, vs in value.items() if any(v != "" for v in vs)
        }
    if isinstance(value, list) and all(isinstance(x, dict) for x in value):
        return [bfcl_choice([item]) for item in value]
    return value


def oracle(suite, row, gold):
    if suite == "oolong_trec_coarse":
        return "Answer: " + str(gold["answers"][0])
    if suite == "oolong_pairs":
        return "\n".join(gold["pairs"]) or "[]"
    if suite == "s_niah":
        return gold["answers"][0]
    if suite == "cuad":
        return json.dumps(
            {
                k: [row["context"][a:b] for a, b in offsets]
                for k, offsets in gold["evidence_offsets"].items()
            }
        )
    if suite == "contractnli":
        return json.dumps({"label": gold["label"]})
    if suite == "unfair_tos":
        return json.dumps(gold["labels"])
    if suite == "mmlu_pro":
        return gold["answer"]
    if suite == "gsm8k":
        return "#### " + gold["numeric_answer"]
    if suite == "bfcl":
        calls = []
        for call in gold["ground_truth"]:
            name, params = next(iter(call.items()))
            if gold["category"] == "simple":
                name = row["tools"][0]["name"]
            schema = next(t["parameters"] for t in row["tools"] if t["name"] == name)
            calls.append(
                {
                    name: {
                        k: bfcl_choice(vs)
                        for k, vs in params.items()
                        if k in schema["properties"] and any(v != "" for v in vs)
                    }
                }
            )
        return json.dumps(calls)
    raise ValueError(suite)


if __name__ == "__main__":
    unittest.main()
