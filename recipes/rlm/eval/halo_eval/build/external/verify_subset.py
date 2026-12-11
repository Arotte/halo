"""Offline integrity checks for the saved inputs and answer keys."""
import collections
import gzip
import hashlib
import json
from pathlib import Path

from ...paths import external_dir


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    report = {}
    for suite, meta in manifest.items():
        rows = {}
        for part in ("inputs", "gold"):
            desc = meta["files"][part]
            raw = gzip.decompress((root / desc["path"]).read_bytes())
            assert hashlib.sha256(raw).hexdigest() == desc["sha256_uncompressed"]
            data = [json.loads(line) for line in raw.splitlines()]
            assert len(data) == meta["count"]
            rows[part] = {r["id"]: r for r in data}
            assert len(rows[part]) == meta["count"]
        assert rows["inputs"].keys() == rows["gold"].keys()
        assert all(i.startswith(suite + "/") for i in rows["inputs"])
        extra = {}
        if suite == "cuad":
            positive = collections.Counter()
            for i, r in rows["inputs"].items():
                spans = rows["gold"][i]["evidence_offsets"]
                assert len(r["questions"]) == len(spans) == 10
                assert {q["clause_type"] for q in r["questions"]} == spans.keys()
                for k, locs in spans.items():
                    positive[k] += bool(locs)
                    for start, end in locs:
                        assert 0 <= start < end <= len(r["context"])
            assert min(positive.values()) > 0
            extra["positive_contracts_by_clause_type"] = positive
        elif suite == "contractnli":
            extra["label_counts"] = collections.Counter(r["label"] for r in rows["gold"].values())
            for i, r in rows["gold"].items():
                assert (r["label"] == "NotMentioned") == (not r["evidence_offsets"])
                assert all(0 <= a < b <= len(rows["inputs"][i]["context"]) for a,b in r["evidence_offsets"])
        elif suite == "oolong_pairs":
            assert all(len(row["pairs"]) == len(set(row["pairs"])) for row in rows["gold"].values())
        elif suite == "s_niah":
            for i, r in rows["gold"].items():
                answer, = r["answers"]
                assert rows["inputs"][i]["prompt"].count(answer) == 1
        elif suite == "unfair_tos":
            extra["positive_sentences"] = sum(bool(r["labels"]) for r in rows["gold"].values())
        elif suite == "ifeval":
            assert all(len(r["instruction_id_list"]) == len(r["kwargs"]) for r in rows["gold"].values())
        report[suite] = {"count": meta["count"], **extra}
    return report


if __name__ == "__main__":
    print(json.dumps(verify(external_dir()), indent=2))
