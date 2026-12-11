"""Offline training-vs-held-out source, exact-text, and bottom-k MinHash check."""
import argparse
import collections
from dataclasses import dataclass
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import re
import unicodedata

WORD = re.compile(r"\w+", re.UNICODE)
WIDTH = 5
SAMPLE = 128
MIN_NEAR_WORDS = 20


def lines(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            if line.strip():
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError(f"{path}:{number} must be a JSON object")
                yield number, data


def streams(path):
    if path.is_dir() and (path / "sources.json").is_file() and (path / "documents").is_dir():
        for src in json.loads((path / "sources.json").read_text()):
            name=src["id"]
            body=(path / "documents" / (name+".txt")).read_text()
            yield name, {"text":body,"source_id":src.get("source_url",name)}
        return
    if path.is_dir():
        path = path / "catalog.jsonl"
    if path.name != "catalog.jsonl":
        for number, row in lines(path):
            yield f"{path.name}#{number}/{row.get('id', '')}", row
        return
    # Core package provenance is evaluator-only; associate it with the matching document, not the model input.
    prov_file = path.parent / "private" / "provenance.jsonl"
    origins = {}
    if prov_file.exists():
        for _, row in lines(prov_file):
            origins[row["id"]] = {d["document_id"]: d["source_id"] for d in row["documents"]}
    for _, row in lines(path):
        base = path.parent.resolve()
        target = (base / row["path"]).resolve()
        if base not in target.parents:
            raise ValueError("Catalog input lies outside its split directory")
        raw = gzip.decompress(target.read_bytes()) if target.suffix == ".gz" else target.read_bytes()
        if "sha256_json" in row and hashlib.sha256(raw).hexdigest() != row["sha256_json"]:
            raise ValueError(f"Catalog hash mismatch for {row['id']}")
        data = json.loads(raw)
        if data["id"] != row["id"]:
            raise ValueError("Package/catalog ID mismatch")
        mapping = origins.get(row["id"], {})
        for doc in data["documents"]:
            if doc["document_id"] in mapping:
                doc["source_id"] = mapping[doc["document_id"]]
        yield f"{path.parent.name}/{row['id']}", data


def source_ids(row):
    values = []
    for field in ("source_id", "source_ids", "filing_id", "accession_number", "source_filing"):
        value = row.get(field)
        if isinstance(value, (str, int)):
            values.append(str(value))
        elif isinstance(value, list):
            values.extend(str(i) for i in value if isinstance(i, (str, int)))
    for field in ("provenance", "metadata"):
        if isinstance(row.get(field), dict):
            values.extend(source_ids(row[field]))
    return set(filter(None, values))


def text_records(row, trail=""):
    # Preserve full document units when known; also search text inside chat, completions and ST/RL wrappers.
    if isinstance(row, str):
        if row.strip():
            yield trail, row, set()
        return
    if isinstance(row, list):
        for index, item in enumerate(row):
            yield from text_records(item, f"{trail}/{index}")
        return
    if not isinstance(row, dict):
        return
    ids = source_ids(row)
    if isinstance(row.get("documents"), (dict, list)):
        docs = row["documents"]
        entries = docs.items() if isinstance(docs, dict) else enumerate(docs)
        for k, doc in entries:
            key = doc.get("document_id", k) if isinstance(doc, dict) else k
            for tag, text, sources in text_records(doc, f"{trail}/documents/{key}"):
                yield tag, text, ids | sources
        return
    for key in ("text", "context", "passage", "contract", "document", "package", "content", "prompt",
                "question", "sentence", "instruction", "input", "inputs", "messages", "conversations",
                "value", "trajectory", "turns", "response", "completion", "output", "chosen", "rejected"):
        if key in row:
            for tag, text, sources in text_records(row[key], trail + "/" + key):
                yield tag, text, ids | sources
    # For a row with only provenance, still record a source collision, then flag missing text.
    if ids:
        yield trail, "", ids


@dataclass(frozen=True)
class Fingerprint:
    exact: bytes
    sketch: tuple
    words: int


def fingerprint(text):
    words = WORD.findall(unicodedata.normalize("NFKC", text).casefold())
    canonical = " ".join(words).encode("utf-8")
    exact = hashlib.sha256(canonical).digest()
    if len(words) < MIN_NEAR_WORDS:
        return Fingerprint(exact, (), len(words))
    heap, retained = [], set()
    for i in range(len(words) - WIDTH + 1):
        value = int.from_bytes(hashlib.blake2b(" ".join(words[i:i+WIDTH]).encode(), digest_size=8).digest(), "big")
        if (len(heap) == SAMPLE and value >= -heap[0]) or value in retained:
            continue
        if len(heap) == SAMPLE:
            retained.remove(-heapq.heapreplace(heap, -value))
        else:
            heapq.heappush(heap, -value)
        retained.add(value)
    return Fingerprint(exact, tuple(sorted(retained)), len(words))


def similarity(a, b):
    # Bottom-k sketch of the union makes this a coordinated estimate of shingle Jaccard.
    union = sorted(a | b)[:SAMPLE]
    return sum(v in a and v in b for v in union) / len(union) if union else 0


def audit(eval_paths, train_paths, threshold=0.8, max_examples=100):
    if not 0 < threshold <= 1 or max_examples < 0:
        raise ValueError("Threshold must be in (0, 1] and max_examples must be nonnegative.")
    report = {"status": "not_checked_no_training_data", "eval_inputs": list(map(str, eval_paths)),
              "training_inputs": list(map(str, train_paths)), "eval_rows": 0, "eval_texts": 0,
              "training_rows": 0, "training_texts": 0, "unscannable_eval_rows": 0,
              "unscannable_training_rows": 0, "training_rows_with_matches": 0,
              "method": {"exact": "SHA256 of NFKC casefolded Unicode word tokens",
                         "near": "bottom-k MinHash estimated Jaccard on five-word shingles",
                         "k": SAMPLE, "min_words_for_near_match": MIN_NEAR_WORDS, "threshold": threshold,
                         "scope": "Whole supplied text fields/documents. Clipped passages and short embedded excerpts may escape detection."},
              "matches_by_type": {"exact": 0, "source_id": 0, "near": 0}, "examples": []}
    exact_ids = collections.defaultdict(list)
    source_docs = collections.defaultdict(set)
    sketches = {}
    postings = collections.defaultdict(list)
    aliases = {}
    for path in eval_paths:
        for rowid, row in streams(path):
            report["eval_rows"] += 1
            has_text = False
            for tag, text, ids in text_records(row):
                fullid = rowid + tag
                for sid in ids:
                    # The metadata-only yield duplicates the source of actual text; collapse by row for source reporting.
                    source_docs[sid].add(rowid)
                if not text.strip():
                    continue
                has_text = True
                report["eval_texts"] += 1
                if not train_paths:
                    continue
                fp = fingerprint(text)
                exact_ids[fp.exact].append(fullid)
                if fp.sketch and fp.exact not in sketches:
                    sketches[fp.exact] = set(fp.sketch)
                    aliases[fp.exact] = fullid
                    for val in fp.sketch:
                        postings[val].append(fp.exact)
            report["unscannable_eval_rows"] += int(not has_text)
    if not report["eval_rows"]:
        raise ValueError("No held-out rows.")
    if not train_paths:
        return report

    def match(kind, training, held_out, score=None):
        report["matches_by_type"][kind] += 1
        if len(report["examples"]) < max_examples:
            example = {"type": kind, "training": training, "held_out": held_out}
            if score is not None:
                example["estimated_jaccard"] = round(score, 5)
            report["examples"].append(example)

    for path in train_paths:
        for rowid, row in streams(path):
            report["training_rows"] += 1
            found = has_text = False
            observed_sources = set()
            for tag, text, ids in text_records(row):
                fullid = rowid + tag
                for sid in ids - observed_sources:
                    for held in sorted(source_docs.get(sid, ())):
                        match("source_id", rowid, held + " [" + sid + "]")
                        found = True
                observed_sources.update(ids)
                if not text.strip():
                    continue
                has_text = True
                report["training_texts"] += 1
                fp = fingerprint(text)
                for held in exact_ids.get(fp.exact, ()):
                    match("exact", fullid, held)
                    found = True
                if fp.sketch:
                    query = set(fp.sketch)
                    potential = set()
                    for val in fp.sketch:
                        potential.update(postings.get(val, ()))
                    for doc_hash in sorted(potential):
                        if doc_hash == fp.exact:
                            continue
                        score = similarity(query, sketches[doc_hash])
                        if score >= threshold:
                            match("near", fullid, aliases[doc_hash], score)
                            found = True
            report["unscannable_training_rows"] += int(not has_text)
            report["training_rows_with_matches"] += int(found)
    if not report["training_rows"]:
        report["status"] = "not_checked_empty_training_data"
    elif report["unscannable_training_rows"] or report["unscannable_eval_rows"]:
        report["status"] = "incomplete_unscannable_rows"
    else:
        report["status"] = "matches_found" if report["training_rows_with_matches"] else "no_matches_at_threshold"
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval", type=Path, action="extend", nargs="+", required=True)
    ap.add_argument("--train", type=Path, action="extend", nargs="+", default=[])
    ap.add_argument("--threshold", type=float, default=0.8)
    ap.add_argument("--max-examples", type=int, default=100)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    output = json.dumps(audit(args.eval, args.train, args.threshold, args.max_examples), indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
