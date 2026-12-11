"""Build the training split: long packages with the training-only fictional contract inside.

    python -m train_data.build --sources train_data/corpus/edgar_manifest.jsonl \
        --tokenizer PATH/tokenizer.json --out eval/data/contracts/train --n 240

The packaging (real EDGAR excerpts as distractors, planting at sentence boundaries, exact
token lengths, gold quote positions) is the evaluation builder's own code, imported from
halo_eval.build.contracts.build. Only three things differ:
  - the planted contract comes from train_data.tasks (training wording only);
  - the lengths are 8k, 16k, 32k, 64k and 128k (the evaluation uses 8k, 32k, 128k, 512k);
  - the sources are the training EDGAR corpus (train_data.sources), split "train".
The output has the same layout as dev/test/fresh, so halo_eval.datasets.load_items and the
scorer read it with split="train".
"""

import argparse
from collections import Counter
import gzip
from pathlib import Path
import random
import sys
import tempfile

from tokenizers import Tokenizer

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

from halo_eval.build.contracts import build as evalbuild  # noqa: E402
from halo_eval.scoring.contracts import SCHEMAS  # noqa: E402

from .tasks import make_train_tasks  # noqa: E402

BINS = (8192, 16384, 32768, 65536, 131072)
SPLIT = "train"
AFTER = "1900-01-01"  # every source in the training corpus; train_data.sources already excluded the eval filings
SEED = 20261209       # different from the evaluation default (20261208)


def build_one(tok, pool, target, seed, index, clean_risks, clean_override, verdict, canary):
    """evalbuild.build_one with the training task generator."""
    ids, inserts, questions, gold, rules, kind = make_train_tasks(seed, index, clean_risks, clean_override, verdict, canary)
    original = evalbuild.make_tasks
    evalbuild.make_tasks = lambda *a: (ids, inserts, questions, gold, rules)
    try:
        data, gold, provenance, n = evalbuild.build_one(tok, pool, target, seed, index, clean_risks,
                                                        clean_override, verdict, canary)
    finally:
        evalbuild.make_tasks = original
    return data, gold, provenance, n, kind


def run(args):
    if evalbuild.digest(args.tokenizer.read_bytes()) != evalbuild.TOKENIZER_SHA:
        raise ValueError("Incorrect Mini tokenizer hash.")
    tok = Tokenizer.from_file(str(args.tokenizer))
    manifest = evalbuild.rows(args.sources)
    if {r["split"] for r in manifest} != {SPLIT}:
        raise ValueError("The training corpus must contain only split 'train' (see train_data.sources).")
    eligible = sorted((r["source_id"], r["sha256"]) for r in manifest if r["eligible"] and r["filing_date"] > AFTER)
    corpus_key = evalbuild.digest(evalbuild.json_bytes(eligible))
    pool = evalbuild.load_sources(args.sources, SPLIT, AFTER, tok)
    if not pool:
        raise ValueError("No eligible training sources after " + AFTER)
    print("train sources", len(pool), "tokens", sum(s["count"][-1] for s in pool), flush=True)
    counts = [args.n // len(BINS) + (i < args.n % len(BINS)) for i in range(len(BINS))]
    args.out.mkdir(parents=True)
    catalog, labels, origins, kinds = [], [], [], Counter()
    for bi, size in enumerate(counts):
        target = BINS[bi]
        schedule = random.Random(evalbuild.stable_seed(args.seed, SPLIT, corpus_key, bi))
        order = schedule.sample(range(size), size)
        clean_r = set(order[:round(size / 3)])
        clean_c = set(schedule.sample(range(size), round(size / 3)))
        verdicts = (["yes", "no", "not_in_contract"] * ((size + 2) // 3))[:size]
        schedule.shuffle(verdicts)
        unknown = [i for i, v in enumerate(verdicts) if v == "not_in_contract"]
        canaries = set(unknown[:2])
        for idx in range(size):
            for attempt in range(5):
                # A rare clash of two identical planted sentences makes a gold quote ambiguous.
                # The evaluation builder refuses such a package; take the next seed.
                seed = evalbuild.stable_seed(args.seed, SPLIT, corpus_key, target, idx, attempt)
                try:
                    data, gold, prov, n, kind = build_one(tok, pool, target, seed, idx, idx in clean_r,
                                                          idx in clean_c, verdicts[idx], idx in canaries)
                    break
                except ValueError as exc:
                    if "Ambiguous" not in str(exc) or attempt == 4:
                        raise
            uid = evalbuild.digest(evalbuild.json_bytes([SPLIT, target, seed]))[:16]
            raw = evalbuild.json_bytes({"id": uid, **data})
            dest = "inputs/" + uid + ".json.gz"
            evalbuild.store(args.out / dest, gzip.compress(raw, compresslevel=4, mtime=0))
            catalog.append({"id": uid, "path": dest, "target_tokens": target, "tokens": n,
                            "sha256_json": evalbuild.digest(raw), "contract_type": kind})
            labels.append({"id": uid, "answers": gold, "canary": idx in canaries,
                           "clean_risks": idx in clean_r, "clean_override": idx in clean_c})
            origins.append({"id": uid, "documents": prov})
            kinds[kind] += 1
        print(SPLIT, target, size, "packages built", flush=True)
    evalbuild.store(args.out / "catalog.jsonl", b"".join(map(evalbuild.json_bytes, catalog)))
    evalbuild.store(args.out / "private" / "gold.jsonl", b"".join(map(evalbuild.json_bytes, labels)))
    evalbuild.store(args.out / "private" / "provenance.jsonl", b"".join(map(evalbuild.json_bytes, origins)))
    evalbuild.store(args.out / "manifest.json", evalbuild.json_bytes({
        "split": SPLIT, "seed": args.seed, "after_exclusive": AFTER, "bins": list(BINS),
        "eligible_corpus_sha256": corpus_key, "packages": len(catalog), "questions": 5 * len(catalog),
        "contract_types": dict(kinds), "source_manifest_sha256": evalbuild.digest(args.sources.read_bytes()),
        "tokenizer_sha256": evalbuild.TOKENIZER_SHA,
        "catalog_sha256": evalbuild.digest((args.out / "catalog.jsonl").read_bytes()),
        "gold_sha256": evalbuild.digest((args.out / "private" / "gold.jsonl").read_bytes())}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, required=True, help="Training EDGAR manifest from train_data.sources.")
    ap.add_argument("--tokenizer", type=Path, required=True, help="Mini tokenizer.json.")
    ap.add_argument("--out", type=Path, required=True, help="New directory, for example eval/data/contracts/train.")
    ap.add_argument("--n", type=int, default=240, help="Packages in total, spread over the five lengths.")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output directory: " + str(args.out))
    if args.n < len(BINS):
        raise ValueError(f"--n must be at least {len(BINS)}")
    destination = args.out
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".building-", dir=destination.parent) as tmp:
        args.out = Path(tmp) / "split"
        run(args)
        args.out.rename(destination)


if __name__ == "__main__":
    main()
