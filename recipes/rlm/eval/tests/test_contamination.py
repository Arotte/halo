import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from halo_eval.build.contracts.contamination import audit


class DuplicateScan(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.eval = self.root / "test"
        (self.eval / "inputs").mkdir(parents=True)
        (self.eval / "private").mkdir()
        self.text = " ".join("word" + str(i) for i in range(420))
        raw = json.dumps({"id": "pkg", "documents": [{"document_id": "A", "text": self.text}]}).encode()
        (self.eval / "inputs" / "p.json.gz").write_bytes(gzip.compress(raw))
        self.dump(self.eval / "catalog.jsonl", [{"id": "pkg", "path": "inputs/p.json.gz",
                                                "sha256_json": hashlib.sha256(raw).hexdigest()}])
        self.dump(self.eval / "private" / "provenance.jsonl",
                  [{"id":"pkg","documents":[{"document_id":"A","source_id":"filing-q"}]}])
        self.train = self.root / "train.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def dump(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    def test_exact_near_source_and_distinct(self):
        self.dump(self.train, [
            {"id":"eq","messages":[{"role":"user","content":self.text.upper()}]},
            {"id":"near","input":{"text":self.text.replace("word175", "different")}},
            {"id":"source","documents":[{"text":"entirely different source passage", "source_id":"filing-q"}]},
            {"id":"distinct","prompt":" ".join("spark" + str(i) for i in range(170))}
        ])
        out = audit([self.eval], [self.train])
        self.assertEqual(out["status"], "matches_found")
        self.assertEqual(out["training_rows"], 4)
        self.assertEqual(out["training_rows_with_matches"], 3)
        self.assertEqual(out["matches_by_type"], {"exact": 1, "source_id": 1, "near": 1})

    def test_misses_and_empty_inputs(self):
        self.assertEqual(audit([self.eval], [])["status"], "not_checked_no_training_data")
        self.dump(self.train, [])
        self.assertEqual(audit([self.eval], [self.train])["status"], "not_checked_empty_training_data")
        self.dump(self.train, [{"id":"q","unknown_format":"unscannable"}])
        self.assertEqual(audit([self.eval], [self.train])["status"], "incomplete_unscannable_rows")
        self.dump(self.train, [{"text":"independent narrative"}])
        self.assertEqual(audit([self.eval], [self.train])["status"], "no_matches_at_threshold")

    def test_simple_jsonl_external_and_resume_with_gzip(self):
        a = self.root / "external.jsonl.gz"
        a.write_bytes(gzip.compress(b'{"id":"x","context":"court agreement"}\n'))
        self.dump(self.train, [{"id":"x","prompt":"court agreement"}])
        out = audit([a], [self.train], max_examples=0)
        self.assertEqual(out["matches_by_type"]["exact"], 1)
        self.assertFalse(out["examples"])


if __name__ == "__main__":
    unittest.main()
