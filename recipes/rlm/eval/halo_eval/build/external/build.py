"""Materialize the ten external controls from verified upstream data. No model calls."""
import argparse
import ast
import collections
import gzip
import hashlib
import itertools
import json
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

from ...paths import external_dir

ROOT = external_dir()
PLAN_COUNTS = {"oolong_trec_coarse": 50, "oolong_pairs": 20, "s_niah": 50,
               "cuad": 50, "contractnli": 100, "unfair_tos": 200,
               "ifeval": 300, "mmlu_pro": 300, "gsm8k": 300, "bfcl": 300}
CLAUSES = ("Parties", "Effective Date", "Expiration Date", "Renewal Term",
           "Notice Period To Terminate Renewal", "Governing Law", "Termination For Convenience",
           "Anti-Assignment", "Cap On Liability", "Liquidated Damages")
TOS_TYPES = ["Limitation of liability", "Unilateral termination", "Unilateral change",
             "Content removal", "Contract by using", "Choice of law", "Jurisdiction", "Arbitration"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def choose(rows, n):
    """Stable sample without replacement; hashes depend only on the source ID."""
    rows = list(rows)
    if len(rows) < n:
        raise ValueError(f"Not enough unique candidates for {n} rows")
    return sorted(rows, key=lambda t: digest(("halo-external-v1/" + t[0]).encode()))[:n]


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def acquire(cache, filename, offline):
    meta = json.loads((ROOT / "sources.json").read_text())[filename]
    path = cache / filename
    if not path.exists():
        if offline:
            raise FileNotFoundError(path)
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            candidate = Path(tmp.name)
        try:
            subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "180",
                            meta["url"], "-o", str(candidate)], check=True)
            if digest(candidate.read_bytes()) != meta["sha256"]:
                raise ValueError(f"Downloaded hash mismatch for {filename}")
            candidate.replace(path)
        finally:
            candidate.unlink(missing_ok=True)
    if path.stat().st_size != meta["bytes"] or digest(path.read_bytes()) != meta["sha256"]:
        raise ValueError(f"Source hash mismatch for {filename}")
    return path


def split_records(source, suite):
    import pyarrow.parquet as pq

    def parquet(name):
        return pq.read_table(source(name)).to_pylist()

    if suite in ("oolong_trec_coarse", "oolong_pairs"):
        rows = [r for file in ("oo2.parquet", "oo3.parquet") for r in parquet(file)
                if r["dataset"] == "trec_coarse"]
        if suite == "oolong_trec_coarse":
            output = []
            for size in (1024, 2048, 4096, 8192, 16384):
                candidates = []
                for r in rows:
                    if r["context_len"] != size:
                        continue
                    inp = {"context": r["context_window_text"], "question": r["question"]}
                    gold = {"answers": ast.literal_eval(r["answer"]), "answer_type": r["answer_type"],
                            "task": r["task"], "context_len_upstream": size,
                            "context_window_id": r["context_window_id"]}
                    candidates.append((str(r["id"]), inp, gold))
                output.extend(choose(candidates, 10))
            return output
        questions = json.loads(source("pairs.json").read_text())
        # Multiple TREC windows exist at a given length. Verify the pair key using
        # the first official task on hidden upstream labels before exposing only unlabeled text.
        ctx = next(r for r in rows if r["context_len"] == 8192)
        evidence = re.findall(r"User: (\d+) .*?\|\| Label: ([^\n]*)",
                              ctx["context_window_text_with_labels"])
        users = sorted({int(user) for user, label in evidence if label.strip() in ("numeric value", "location")})
        reference = next(q for q in questions if q["id"] == "1")
        assert {str(p) for p in itertools.combinations(users, 2)} == set(reference["answer"])
        all_users = {int(user) for user, _ in evidence}
        for q in questions:
            assert all(int(uid) in all_users for pair in q["answer"] for uid in re.findall(r"\d+", pair))
        return [(q["id"], {"context": ctx["context_window_text"], "question": q["question"]},
                 {"pairs": q["answer"], "context_len_upstream": 8192,
                  "context_window_id": ctx["context_window_id"], "trec_source_id": ctx["id"]})
                for q in questions]

    if suite == "s_niah":
        output = []
        for variant in ("niah_single_1", "niah_single_2"):
            candidates = []
            for r in parquet(variant + "-00000-of-00001.parquet"):
                if len(r["outputs"]) != 1 or r["input"].count(r["outputs"][0]) != 1:
                    continue
                candidates.append((f"{variant}/{r['index']}", {"prompt": r["input"]},
                                   {"answers": r["outputs"], "variant": variant,
                                    "upstream_length": r["length"]}))
            output.extend(choose(candidates, 25))
        return output

    if suite == "cuad":
        with zipfile.ZipFile(source("cuad.zip")) as z:
            contracts = json.loads(z.read("test.json"))["data"]
        result = []
        for c in contracts:
            paragraph, = c["paragraphs"]
            relevant = {q["id"].rsplit("__", 1)[1]: q for q in paragraph["qas"]}
            text = paragraph["context"]
            questions = []
            answers = {}
            for typ in CLAUSES:
                q = relevant[typ]
                spans = []
                for ans in q["answers"]:
                    a = ans["answer_start"]
                    b = a + len(ans["text"])
                    assert text[a:b] == ans["text"]
                    spans.append([a, b])
                assert bool(spans) != q["is_impossible"]
                questions.append({"clause_type": typ, "question": q["question"], "question_id": q["id"]})
                answers[typ] = spans
            result.append((c["title"], {"context": text, "questions": questions},
                           {"evidence_offsets": answers}))
        return choose(result, 50)

    if suite == "contractnli":
        with zipfile.ZipFile(source("nli.zip")) as z:
            corpus = json.loads(z.read("contract-nli/test.json"))
        candidates = collections.defaultdict(list)
        for d in corpus["documents"]:
            for hid, a in d["annotation_sets"][0]["annotations"].items():
                label = a["choice"]
                spans = [d["spans"][i] for i in a["spans"]]
                assert all(0 <= start < end <= len(d["text"]) for start, end in spans)
                assert (label == "NotMentioned") == (not spans)
                ident = f"{d['id']}/{hid}"
                inp = {"context": d["text"], "hypothesis": corpus["labels"][hid]["hypothesis"]}
                candidates[label].append((ident, inp, {"label": label, "evidence_offsets": spans}))
        return [item for label, n in [("Entailment", 34), ("Contradiction", 33), ("NotMentioned", 33)]
                for item in choose(candidates[label], n)]

    if suite == "unfair_tos":
        return choose(((str(i), {"sentence": r["text"], "classes": TOS_TYPES},
                        {"labels": [TOS_TYPES[n] for n in r["labels"]]})
                       for i, r in enumerate(parquet("lex.parquet"))), 200)
    if suite == "mmlu_pro":
        domains = collections.defaultdict(list)
        for r in parquet("mmlu.parquet"):
            assert ord(r["answer"]) - ord("A") == r["answer_index"] < len(r["options"])
            domains[r["category"]].append((str(r["question_id"]),
                                           {"question": r["question"], "choices": r["options"]},
                                           {"answer_index": r["answer_index"], "answer": r["answer"],
                                            "subject": r["category"]}))
        k, extra = divmod(300, len(domains))
        return [item for i, domain in enumerate(sorted(domains))
                for item in choose(domains[domain], k + int(i < extra))]
    if suite == "ifeval":
        return choose(((str(r["key"]), {"prompt": r["prompt"]},
                        {"instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]})
                       for r in jsonlines(source("ifeval.jsonl"))), 300)
    if suite == "gsm8k":
        rows = jsonlines(source("gsm.jsonl"))
        return choose(((str(i), {"question": r["question"]},
                        {"numeric_answer": r["answer"].rsplit("#### ", 1)[1].strip()})
                       for i, r in enumerate(rows)), 300)
    if suite == "bfcl":
        output = []
        for kind in ("simple", "multiple", "parallel", "parallel_multiple"):
            questions = jsonlines(source(f"bfcl-{kind}-input.jsonl"))
            expected = {r["id"]: r["ground_truth"] for r in jsonlines(source(f"bfcl-{kind}-gold.jsonl"))}
            output.extend(choose(((r["id"], {"question": r["question"], "tools": r["function"]},
                                   {"ground_truth": expected[r["id"]], "category": kind, "language": "Python"})
                                  for r in questions), 75))
        return output
    raise ValueError(suite)


def pack(rows):
    raw = b"".join((json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
                   for r in rows)
    return raw, gzip.compress(raw, compresslevel=6, mtime=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--suite", choices=PLAN_COUNTS, action="append", help="Default: build all suites")
    args = p.parse_args()
    meta = json.loads((ROOT / "catalog.json").read_text())
    manifest = {}
    for suite in args.suite or PLAN_COUNTS:
        rows = split_records(lambda name: acquire(args.cache, name, args.offline), suite)
        assert len(rows) == PLAN_COUNTS[suite] == len({r[0] for r in rows})
        dest = args.output / "data" / suite
        dest.mkdir(parents=True, exist_ok=True)
        entry = dict(meta[suite], count=len(rows), files={})
        for i, name in [(1, "inputs"), (2, "gold")]:
            records = [dict(id=suite + "/" + row[0], **row[i]) for row in rows]
            raw, packed = pack(records)
            target = dest / (name + ".jsonl.gz")
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as f:
                f.write(packed)
                tmp = Path(f.name)
            tmp.replace(target)
            entry["files"][name] = {"path": target.relative_to(args.output).as_posix(),
                                    "sha256_uncompressed": digest(raw), "bytes_uncompressed": len(raw)}
        manifest[suite] = entry
        print(suite, len(rows), flush=True)
    name = "manifest.json" if not args.suite else "manifest." + "+".join(args.suite) + ".json"
    (args.output / name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
