"""Tests for the training-data code. Run from the repository root:

    python -m unittest discover -s train_data/tests -t .

The build test needs the Mini tokenizer: set HALO_MINI_TOKENIZER to the folder that holds
tokenizer.json and chat_template.jinja. Without it, that test is skipped.
"""

import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval"))

from halo_eval.scoring import contracts as scorer  # noqa: E402
from train_data import bank  # noqa: E402
from train_data.guard import eval_sentences, leaks  # noqa: E402
from train_data.grpo import reward  # noqa: E402
from train_data.pick import passes, rows_for  # noqa: E402
from train_data.tasks import fill, make_train_tasks  # noqa: E402
from train_data.vllm_router import VLLMRouter  # noqa: E402

VALUES = {"n": 60, "amount": 120, "days": 30, "usd": 45, "value": 9, "item": "guest pass",
          "scalar": "refund request", "party": "the club", "customer": "the member", "thing": "membership"}


def all_bank_sentences():
    out = []
    for rule in bank.RULES.values():
        out += rule["risk"] + rule["permitted"] + rule["conditions"]
    out += bank.FEE_FORMS + bank.SCALAR_FORMS + bank.NOTICE_FORMS + bank.RIDER_INTROS
    for _, allows, refuses, _ in bank.TOPICS:
        out += allows + [refuses]
    return [fill(s, **VALUES) for s in out]


class Bank(unittest.TestCase):
    def test_no_evaluation_sentence_in_the_bank(self):
        patterns = eval_sentences()
        for sentence in all_bank_sentences():
            self.assertEqual(leaks(sentence, patterns), [], sentence)

    def test_the_eval_patterns_catch_the_eval_sentences(self):
        # The guard is only useful if it recognises the evaluation's own wording.
        patterns = eval_sentences()
        for text in ["The subscription renews annually unless cancellation arrives at least 60 days before expiry.",
                     "The minimum notice period for a customer cancellation is 30 calendar days.",
                     "The invoice dispute window is 12 business days.",
                     "Cheques are not accepted in payment of invoices."]:
            self.assertTrue(leaks(text, patterns), text)

    def test_every_type_has_fees_and_two_topics(self):
        for kind in bank.CONTRACT_TYPES:
            self.assertGreaterEqual(len(bank.FEES[kind] + bank.GENERIC_FEES), 7, kind)
            self.assertGreaterEqual(sum(t[3] is None or kind in t[3] for t in bank.TOPICS), 2, kind)

    def test_fill_capitalises_sentences(self):
        self.assertEqual(fill("{customer} may leave. {party} agrees.", customer="the member", party="the club"),
                         "The member may leave. The club agrees.")


class Tasks(unittest.TestCase):
    def test_answers_have_the_evaluation_shape_and_unique_quotes(self):
        kinds = set()
        for seed in range(300):
            ids, inserts, prompts, answers, playbook, kind = make_train_tasks(
                seed, seed, seed % 3 == 0, seed % 2 == 0, ["yes", "no", "not_in_contract"][seed % 3], seed % 7 == 0)
            kinds.add(kind)
            self.assertEqual(set(prompts), {"R1", "R2", "C1", "C3", "C6"})
            shown = {p["rule"] for p in playbook}
            for risk in answers["C3"]:
                self.assertIn(risk["rule"], shown)
            for doc, items in inserts.items():
                bodies = [body for _, body in items]
                for ev in [answers["R1"], answers["C6"], answers["C1"], *answers["R2"], *answers["C3"]]:
                    if ev.get("quote") and ev["document_id"] == doc:
                        self.assertEqual(sum(b.count(ev["quote"]) for b in bodies), 1, (seed, ev["quote"]))
        self.assertEqual(kinds, set(bank.CONTRACT_TYPES))


@unittest.skipUnless(os.environ.get("HALO_MINI_TOKENIZER"), "set HALO_MINI_TOKENIZER to run the build test")
class Build(unittest.TestCase):
    def test_build_a_small_split_and_score_its_gold(self):
        corpus = ROOT / "eval" / "data" / "corpus"
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # Stand-in sources: the evaluation corpus relabelled. Only for this test; the real
            # training corpus comes from train_data.sources and excludes these documents.
            (tmp / "edgar").mkdir()
            rows = []
            for line in (corpus / "edgar_manifest.jsonl").read_text().splitlines()[:40]:
                row = json.loads(line)
                row.update(split="train", filing_date="2026-12-08")
                shutil.copy(corpus / row["path"], tmp / row["path"])
                rows.append(json.dumps(row))
            (tmp / "edgar_manifest.jsonl").write_text("\n".join(rows) + "\n")
            out = tmp / "split"
            subprocess.run([sys.executable, "-m", "train_data.build", "--sources", str(tmp / "edgar_manifest.jsonl"),
                            "--tokenizer", str(Path(os.environ["HALO_MINI_TOKENIZER"]) / "tokenizer.json"),
                            "--out", str(out), "--n", "5"], check=True, cwd=ROOT, capture_output=True)
            gold = {json.loads(x)["id"]: json.loads(x) for x in (out / "private" / "gold.jsonl").read_text().splitlines()}
            catalog = [json.loads(x) for x in (out / "catalog.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(r["target_tokens"] for r in catalog), [8192, 16384, 32768, 65536, 131072])
            patterns = eval_sentences()
            for row in catalog:
                self.assertTrue(row["target_tokens"] * 0.99 <= row["tokens"] <= row["target_tokens"])
                pkg = json.loads(gzip.decompress((out / row["path"]).read_bytes()))
                docs = {d["document_id"]: d["text"] for d in pkg["documents"]}
                self.assertEqual(leaks(" ".join(docs.values()), patterns), [])
                for q in pkg["questions"]:
                    target = gold[row["id"]]["answers"][q["task"]]
                    result = scorer.score(q["task"], scorer.gold_response(q["task"], target), target, docs)
                    self.assertEqual(result["score"], 1.0, (row["id"], q["task"]))


def trace(task="R1", score=1.0, status="final", errors=0, effort="low", turns=3, sample=0, qid="p/R1"):
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
    for t in range(turns):
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{t}", "type": "function", "function": {"name": "python_console", "arguments": "{}"}}]})
        if t < turns - 1:
            messages.append({"role": "tool", "tool_call_id": f"c{t}", "content": "out"})
    return {"id": qid, "task": task, "bin": 8192, "contract_type": "gym", "sample": sample, "effort": effort,
            "status": status, "console_errors": errors,
            "root_calls": turns, "messages": messages, "reasoning": ["r"] * turns, "answer": {},
            "score": {"score": score, "format_valid": True, "quotes_valid": True}}


class Pick(unittest.TestCase):
    def test_filter(self):
        self.assertTrue(passes(trace(), 1))
        self.assertFalse(passes(trace(score=0.5), 1))
        self.assertTrue(passes(trace(task="C3", score=0.8), 1))
        self.assertFalse(passes(trace(status="turn_limit"), 1))
        self.assertFalse(passes(trace(errors=2), 1))

    def test_turn_rows_end_on_one_assistant_turn_with_its_reasoning(self):
        rows = rows_for(trace(turns=3), [], "turns")
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["messages"][-1]["role"], "assistant")
            self.assertEqual(row["messages"][-1]["reasoning_content"], "r")
            self.assertEqual(sum("reasoning_content" in m for m in row["messages"]), 1)
        self.assertEqual(len(rows_for(trace(turns=3), [], "trace")), 1)

    def test_pick_keeps_the_shortest_two_per_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "meta.json").write_text(json.dumps({"split": "train", "tools": []}))
            rows = [trace(turns=t, sample=t) for t in (5, 2, 3, 4)] + [trace(task="C1", qid="p/C1")]
            (tmp / "traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            subprocess.run([sys.executable, "-m", "train_data.pick", "--traces", str(tmp / "traces.jsonl"),
                            "--out", str(tmp / "out"), "--format", "trace"], check=True, cwd=ROOT, capture_output=True)
            stats = json.loads((tmp / "out" / "stats.json").read_text())
            self.assertEqual(stats["picked_traces"], 3)
            kept = [json.loads(x) for x in (tmp / "out" / "sft.jsonl").read_text().splitlines()]
            self.assertEqual(sorted(r["sample"] for r in kept if r["task"] == "R1"), [2, 3])

    def test_pick_refuses_dev_traces(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "meta.json").write_text(json.dumps({"split": "dev", "tools": []}))
            (tmp / "traces.jsonl").write_text(json.dumps(trace()) + "\n")
            run = subprocess.run([sys.executable, "-m", "train_data.pick", "--traces", str(tmp / "traces.jsonl"),
                                  "--out", str(tmp / "out")], cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("only from the train split", run.stderr)


class Router(unittest.TestCase):
    def test_payload_sends_seed_temperature_and_effort(self):
        router = VLLMRouter(None, "http://host:8000/", None, 17003, "high")
        payload = router.build_payload([{"role": "user", "content": "x"}], 100, None)
        self.assertEqual(router.endpoint, "http://host:8000/v1/chat/completions")
        self.assertEqual(payload["seed"], 17003)
        self.assertEqual(payload["temperature"], 1.0)
        self.assertEqual(payload["chat_template_kwargs"], {"reasoning_effort": "high"})
        self.assertEqual(payload["model"], "thinkingmachines/inkling-2-mini")


class Grpo(unittest.TestCase):
    def test_reward_terms(self):
        self.assertEqual(reward(trace(turns=3), {}), 1.0)
        self.assertEqual(reward(trace(turns=8), {}), 0.94)
        self.assertEqual(reward(trace(score=0.0, status="turn_limit", turns=10), {}), -0.6)
        flag = dict(trace(task="C3", score=0.0), answer=[{"rule": "renewal"}])
        self.assertEqual(reward(flag, []), -0.5)
        accuse = dict(trace(task="C6", score=0.0), answer={"override_id": "A-100"})
        self.assertEqual(reward(accuse, {"override_id": None}), -0.5)

    def test_questions_and_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "meta.json").write_text(json.dumps({"split": "train", "tools": [{"t": 1}]}))
            rows = []
            for q, scores in (("p/R1", [1, 0, 1, 0]), ("q/R1", [1, 1, 1, 1]), ("r/R1", [0, 0, 0, 0])):
                for k, s in enumerate(scores):
                    rows.append(dict(trace(score=float(s), sample=k, qid=q), package=q.split("/")[0]))
            (tmp / "traces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            gold = "".join(json.dumps({"id": p, "answers": {"R1": {"value": 1}}}) + "\n" for p in "pqr")
            (tmp / "gold.jsonl").write_text(gold)
            subprocess.run([sys.executable, "-m", "train_data.grpo", "questions", "--traces", str(tmp / "traces.jsonl"),
                            "--out", str(tmp / "ids.txt"), "--n", "2"], check=True, cwd=ROOT, capture_output=True)
            self.assertEqual((tmp / "ids.txt").read_text().split(), ["p/R1", "r/R1"])
            subprocess.run([sys.executable, "-m", "train_data.grpo", "groups", "--traces", str(tmp / "traces.jsonl"),
                            "--gold", str(tmp / "gold.jsonl"), "--out", str(tmp / "g")], check=True, cwd=ROOT,
                           capture_output=True)
            groups = [json.loads(x) for x in (tmp / "g" / "grpo.jsonl").read_text().splitlines()]
            self.assertEqual(len(groups), 1)  # q and r have equal rewards and are dropped
            g = groups[0]
            self.assertEqual(g["id"], "p/R1")
            self.assertEqual(g["rewards"], [1.0, 0.0, 1.0, 0.0])
            self.assertEqual([m["role"] for m in g["prompt"]], ["system", "user"])
            self.assertEqual(g["completions"][0][0]["role"], "assistant")
            self.assertEqual(g["tools"], [{"t": 1}])


if __name__ == "__main__":
    unittest.main()


class Sources(unittest.TestCase):
    def test_sec_download_fills_text_and_hashes(self):
        from unittest import mock
        from train_data import sources

        raw = (b"<html><head><style>p{}</style><title>x</title></head><body><p>AMENDED AND RESTATED BYLAWS"
               b"</p><p>Section&nbsp;1. Meetings &amp; notice.</p><table><tr><td>A</td><td>B</td></tr></table>"
               b"<script>var a=1;</script></body></html>")
        text = sources.html_to_text(raw)
        self.assertIn("AMENDED AND RESTATED BYLAWS", text)
        self.assertIn("Section 1. Meetings & notice.", text)
        self.assertNotIn("var a", text)
        self.assertNotIn("p{}", text)
        self.assertEqual(sources.edgar.normalize(text).split("\n\n")[0], "AMENDED AND RESTATED BYLAWS")
        row = {"url": "https://www.sec.gov/Archives/edgar/data/1/2/ex3-1.htm", "text": "", "text_status": "not_requested",
               "raw_sha256": None, "text_hash": None}
        with mock.patch.object(sources, "sec_download", return_value=raw):
            self.assertTrue(sources.fill_from_sec(row, Path("."), "ua"))
        self.assertEqual(row["text_status"], "downloaded from sec.gov")
        self.assertEqual(row["raw_sha256"], sources.edgar.digest(raw))
        self.assertEqual(row["text_hash"], sources.edgar.digest(row["text"].encode()))
        with mock.patch.object(sources, "sec_download", return_value=None):
            self.assertFalse(sources.fill_from_sec(dict(row, text=""), Path("."), "ua"))
        # EDGAR's SGML filing tags are dropped, whether they wrap the HTML or plain text.
        wrapped = (b"<DOCUMENT>\n<TYPE>EX-3.1\n<SEQUENCE>2\n<FILENAME>ex3-1.htm\n<DESCRIPTION>EX-3.1\n<TEXT>\n"
                   + raw + b"\n</TEXT>\n</DOCUMENT>\n")
        self.assertEqual(sources.edgar.normalize(sources.html_to_text(wrapped)), sources.edgar.normalize(text))
        plain = b"<TYPE>EX-4.1\n<SEQUENCE>3\n<FILENAME>ex4-1.txt\n<TEXT>\nINDENTURE dated as of 1 Dec\n</TEXT>\n"
        self.assertEqual(sources.html_to_text(plain).strip(), "INDENTURE dated as of 1 Dec")
        flat = "EX-3.1 2 ex3-1.htm EX-3.1\n\nBYLAWS OF THE COMPANY\n".encode()
        self.assertEqual(sources.html_to_text(flat).strip(), "BYLAWS OF THE COMPANY")
        # Only EDGAR archive URLs are ever requested.
        self.assertIsNone(sources.sec_download("https://example.com/x.htm", Path("."), "ua"))

    def test_weekly_selection_excludes_eval_issuers_and_duplicates(self):
        from datetime import date
        import random as _random
        from train_data import sources

        def body(seed):
            r = _random.Random(seed)
            words = ["the", "agreement", "party", "lease", "term", "to", "of", "and", "for", "in", "a", "is"]
            return " ".join(r.choice(words) + str(r.randrange(10_000)) if i % 3 else r.choice(words)
                            for i in range(3000)) + "\n"

        rows, metadata = [], {}
        for i in range(12):
            acc = f"0000000000-26-{i:06d}"
            day = date(2026, 11, 1 + 2 * i)
            cik = "999" if i == 0 else str(100 + i)
            text = body(0) if i == 11 else body(i)  # filing 11 duplicates filing 0's text
            rows.append({"accession_no": acc, "exhibit_id": f"ex{i}", "cik": cik, "text": text,
                         "url": "https://www.sec.gov/Archives/edgar/data/x", "exhibit_type": "EX-10.1",
                         "description": "EX-10.1", "exhibit_shard": "s", "raw_sha256": "r", "text_hash": "t"})
            metadata[acc] = {"accession_no": acc, "filing_date": day.isoformat(), "cik": cik, "co_registrant_ciks": None,
                             "company_name": f"Co {i}", "form": "8-K", "filing_index_url": "u"}
        # The evaluation corpus holds issuer 999 (filing 0); filing 11 has the same text as filing 0.
        prior = [{"accession": "eval-1", "issuer_family_ciks": ["999"], "sha256": sources.edgar.digest(body(0).encode()),
                  "duplicate_sketch": [format(v, "016x") for v in sorted(sources.edgar.sketch(body(0)))]}]
        kept = sources.select_weekly(rows, metadata, date(2026, 10, 31), date(2026, 11, 30), prior, 100)
        accessions = {r["accession"] for r in kept}
        self.assertNotIn("0000000000-26-000000", accessions)
        self.assertNotIn("0000000000-26-000011", accessions)
        self.assertEqual(len(accessions), 10)
        self.assertEqual(len(sources.select_weekly(rows, metadata, date(2026, 10, 31), date(2026, 11, 30), prior, 4)), 4)
