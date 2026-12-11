"""Keep the evaluation data out of training.

    python -m train_data.guard freeze                     # once, before any training data exists
    python -m train_data.guard check --train eval/data/contracts/train [--rows FILE ...]

freeze  writes the SHA-256 of every file in the dev, test and fresh splits to
        train_data/eval-hashes.json. Commit it. The write-up quotes it.
check   1. confirms the evaluation splits still match those hashes;
        2. runs the evaluation's contamination audit (exact, source-ID and near-duplicate
           matching) of the training data against dev, test, fresh, everyday and the external
           suites, and requires zero matches;
        3. scans the training packages and rows for any planted sentence of the evaluation
           generator, and requires zero hits.
It exits with an error if any check fails, and writes a JSON report with --out.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
sys.path.insert(0, str(EVAL))

from halo_eval.build.contracts import contamination  # noqa: E402
from halo_eval.build.contracts import tasks as evaltasks  # noqa: E402

HASHES = Path(__file__).resolve().parent / "eval-hashes.json"
SPLITS = ("dev", "test", "fresh")


def split_hashes():
    out = {}
    for split in SPLITS:
        folder = EVAL / "data" / "contracts" / split
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            data = path.read_bytes()
            if path.suffix != ".gz":
                # Git for Windows (core.autocrlf) checks text files out with CRLF. Hash the LF form,
                # which is what git stores, so the same data gives the same hash on every machine.
                data = data.replace(b"\r\n", b"\n")
            out[path.relative_to(EVAL).as_posix()] = hashlib.sha256(data).hexdigest()
    return out


def _pattern(template):
    """A regex for one evaluation template. {w} matches words; any other placeholder a number."""
    out, last = [], 0
    for m in re.finditer(r"\{([^}]*)\}", template):
        out += [re.escape(template[last:m.start()]), r"[^.]+?" if m.group(1) == "w" else r"\d+"]
        last = m.end()
    return re.compile("".join(out + [re.escape(template[last:])]))


def eval_sentences():
    """Every planted sentence form of the evaluation generator, as regexes."""
    texts = []
    for _, _, positives, allowed in evaltasks.RULES.values():
        texts += list(positives) + [allowed]
    for _, *sentences in evaltasks.CONTACTS:
        texts += sentences
    texts += evaltasks.DENIALS
    texts += ["The customer must give at least {} calendar days' written notice to end service.",
              "Written notice of cancellation must reach the provider {} calendar days before service ends.",
              "The minimum notice period for a customer cancellation is {} calendar days."]
    texts += ["The {w} window is {} business days.", "must be raised within {} business days after receipt.",
              "The {w} fee is USD {}.", "the scheduled fee is USD {}.", "For this account, {w} is fixed at {}."]
    return [_pattern(t) for t in texts]


def leaks(text, patterns):
    return sorted({p.pattern for p in patterns if p.search(text)})


def package_texts(folder):
    for line in (folder / "catalog.jsonl").read_text().splitlines():
        row = json.loads(line)
        data = json.loads(gzip.decompress((folder / row["path"]).read_bytes()))
        yield row["id"], " ".join(d["text"] for d in data["documents"]) + " " + " ".join(
            q["question"] for q in data["questions"])


def check(args):
    report = {"eval_hashes": "ok", "contamination": None, "template_leaks": []}
    failed = []
    if not HASHES.exists():
        failed.append("eval-hashes.json is missing: run `python -m train_data.guard freeze` first")
    else:
        saved = json.loads(HASHES.read_text())
        now = split_hashes()
        changed = sorted(k for k in saved.keys() | now.keys() if saved.get(k) != now.get(k))
        if changed:
            report["eval_hashes"] = changed[:50]
            failed.append(f"{len(changed)} evaluation files changed since freeze")
    held_out = [EVAL / "data" / "contracts" / s for s in SPLITS] + [EVAL / "data" / "everyday"] + sorted(
        (EVAL / "data" / "external" / "data").glob("*/inputs.jsonl.gz"))
    train_paths = [args.train] + list(args.rows)
    audit = contamination.audit(held_out, train_paths)
    report["contamination"] = {k: audit[k] for k in ("status", "training_rows", "training_rows_with_matches",
                                                      "matches_by_type", "examples")}
    if audit["status"] != "no_matches_at_threshold":
        failed.append("contamination audit: " + audit["status"])
    patterns = eval_sentences()
    for uid, text in package_texts(args.train):
        hit = leaks(text, patterns)
        if hit:
            report["template_leaks"].append({"package": uid, "patterns": hit})
    for path in args.rows:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as fh:
            for number, line in enumerate(fh, 1):
                # Rows quote the training packages, so the same scan applies to them.
                hit = leaks(line, patterns)
                if hit:
                    report["template_leaks"].append({"rows": f"{path.name}:{number}", "patterns": hit})
    if report["template_leaks"]:
        failed.append(f"{len(report['template_leaks'])} items contain evaluation sentences")
    report["result"] = "fail" if failed else "pass"
    report["failures"] = failed
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({"result": report["result"], "failures": failed}, indent=1))
    if failed:
        raise SystemExit(1)


def main():
    if not sys.flags.utf8_mode:
        # The evaluation's contamination audit reads files without naming an encoding; on Windows
        # that means cp1250/cp1252. Rerun in UTF-8 mode instead of changing the evaluation code.
        import subprocess
        raise SystemExit(subprocess.run([sys.executable, "-X", "utf8", "-m", "train_data.guard", *sys.argv[1:]]).returncode)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="Hash the dev, test and fresh splits.")
    c = sub.add_parser("check", help="Check a training split and training rows.")
    c.add_argument("--train", type=Path, required=True, help="The training split directory.")
    c.add_argument("--rows", type=Path, nargs="*", default=[], help="Training row files (JSONL), such as sft.jsonl.")
    c.add_argument("--out", type=Path, help="Write the full report here.")
    args = ap.parse_args()
    if args.cmd == "freeze":
        if HASHES.exists():
            raise SystemExit("eval-hashes.json exists already. Delete it only if the evaluation data changed on purpose.")
        HASHES.write_text(json.dumps(split_hashes(), indent=1, sort_keys=True) + "\n")
        print("wrote", HASHES)
    else:
        check(args)


if __name__ == "__main__":
    main()
