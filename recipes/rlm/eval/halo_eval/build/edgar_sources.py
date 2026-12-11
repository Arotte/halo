"""Build source-disjoint SEC material-contract corpora from dated EDGAR exhibits.

Frozen snapshot: python -m halo_eval.build.edgar_sources --cache CACHE --output data/corpus
New filings: python -m halo_eval.build.edgar_sources --fresh --revision main --since YYYY-MM-DD
             --exclude-manifest data/corpus/edgar_manifest.jsonl --cache CACHE --output NEW
Requires Python 3.9+, pyarrow and curl. No API credentials.
"""

import argparse
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = "ZipLime/sec-8k-events"
REVISION = "72de5b3b46cd51f9b6ba62cf40c70f9596f549b1"
RELEASE = date(2026, 11, 20)
FRESH_FROM = date(2026, 12, 3)
FILING_COLUMNS = [
    "accession_no",
    "filing_date",
    "company_name",
    "cik",
    "co_registrant_ciks",
    "filing_index_url",
    "form",
]
EXHIBIT_COLUMNS = [
    "accession_no",
    "cik",
    "exhibit_id",
    "exhibit_type",
    "description",
    "url",
    "filename",
    "text",
    "raw_sha256",
    "text_hash",
    "text_status",
    "accepted_at",
]
AGREEMENT = re.compile(
    r"\b(agreement|amendment|indenture|lease|employment offer|purchase contract|deed of trust|guaranty|promissory note)\b",
    re.I,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, dest):
    """Cache a complete HTTP response. The mirror serves public SEC files off-origin."""
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        part = Path(temp.name)
    try:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "12",
                "--max-time",
                "180",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        part.replace(dest)
        time.sleep(0.25)
    finally:
        part.unlink(missing_ok=True)


def index_revision(revision, cache):
    if revision != "main":
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            raise ValueError("Use a full commit SHA or main.")
        return revision
    # main is resolved per run, never kept in a long-lived directory cache.
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        file = Path(tmp) / "revision.json"
        fetch(f"https://huggingface.co/api/datasets/{REPO}", file)
        return json.loads(file.read_text())["sha"]


def list_shards(category, revision, cache):
    file = cache / (category + ".json")
    fetch(
        f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/data/{category}?limit=1000",
        file,
    )
    entries = [
        e for e in json.loads(file.read_text()) if e["path"].endswith(".parquet")
    ]
    if len(entries) >= 1000:
        raise ValueError(
            "Shard inventory exceeds a page. Paginate before using this newer layout."
        )
    return sorted(entries, key=lambda x: x["path"])


def shard(entry, revision, cache):
    filename = entry["path"]
    path = cache / filename
    fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{filename}", path)
    if (
        path.stat().st_size != entry["size"]
        or digest(path.read_bytes()) != entry["lfs"]["oid"]
    ):
        raise ValueError(f"Source shard failed its published SHA-256 check: {path}")
    return path


def find_exhibits(revision, cache, earliest):
    found = []
    # This upstream appends small time-ordered daily exhibit shards. The frozen snapshot
    # has a known shard range; later snapshots can be refreshed from their newest daily tail.
    entries = list_shards("exhibits", revision, cache)
    for entry in reversed(entries):
        if revision == REVISION and entry["path"] < "data/exhibits/part-00088.parquet":
            break
        path = shard(entry, revision, cache)
        table = pq.read_table(path, columns=EXHIBIT_COLUMNS)
        last = pc.max(table["accepted_at"]).as_py()
        if last and last.date() < earliest - timedelta(days=7):
            break
        table = table.filter(pc.starts_with(table["exhibit_type"], "EX-10"))
        for row in table.to_pylist():
            body = row["text"] or ""
            if (
                row["text_status"] == "read"
                and len(body) >= 5000
                and AGREEMENT.search(body[:5000])
                and row["url"].startswith("https://www.sec.gov/Archives/edgar/data/")
            ):
                if digest(body.encode()) != row["text_hash"]:
                    raise ValueError(f"Exhibit text hash mismatch: {row['exhibit_id']}")
                row["exhibit_shard"] = entry["path"]
                found.append(row)
    return found


def filing_metadata(revision, cache, accessions):
    found = {}
    for entry in list_shards("filings", revision, cache):
        path = shard(entry, revision, cache)
        table = pq.read_table(
            path,
            columns=FILING_COLUMNS,
            filters=[("accession_no", "in", list(accessions))],
        )
        for row in table.to_pylist():
            found[row["accession_no"]] = row
    return found


def normalize(text):
    # Preserve genuine paragraph boundaries and collapse visual line wraps inside paragraphs.
    return (
        "\n\n".join(
            " ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()
        )
        + "\n"
    )


def sketch(text):
    # Stable bottom-k of normalized nine-token shingles, sampled 1/16 for speed.
    tokens = re.findall(r"[a-z]+|\d+", text.lower())
    vals = set()
    for i in range(len(tokens) - 8):
        if tokens[i] not in {"the", "to", "in", "for", "is", "and", "of", "a"}:
            continue
        h = hashlib.blake2b(
            " ".join(tokens[i : i + 9]).encode(), digest_size=8
        ).digest()
        if h[0] < 16:
            vals.add(int.from_bytes(h, "big"))
    return set(sorted(vals)[:96])


def similar(a, b):
    union = sorted(a | b)[:96]
    return bool(union) and sum(k in a and k in b for k in union) / len(union) >= 0.60


def issuer_keys(filing):
    extra = filing["co_registrant_ciks"] or []
    if isinstance(extra, str):
        extra = re.findall(r"\d+", extra)
    return sorted(
        {str(int(c)) for c in [filing["cik"], *extra] if c and str(c).isdigit()}
    )


def choose(rows, metadata, since, through, fresh_only, exclude):
    target = 5_000_000  # enough character diversity for a half-million-token package per split
    chars, counts, salts = Counter(), Counter(), {}
    kept, used_hashes, prior_sketches = [], set(), []
    excluded_accessions = {r["accession"] for r in exclude}
    for record in exclude:
        salts.update({c: "excluded" for c in record["issuer_family_ciks"]})
        used_hashes.add(record["sha256"])
        prior_sketches.append(set(int(x, 16) for x in record["duplicate_sketch"]))
    seen = set()
    for item in sorted(rows, key=lambda r: digest(r["exhibit_id"].encode())):
        access = item["accession_no"]
        filing = metadata.get(access)
        if not filing or access in excluded_accessions:
            continue
        day = date.fromisoformat(str(filing["filing_date"]))
        if not since < day <= through or day <= RELEASE:
            continue
        ciks = issuer_keys(filing)
        if not ciks or item["cik"].lstrip("0") not in ciks:
            continue
        name = item["exhibit_id"]
        if name in seen:
            continue
        seen.add(name)
        existing = {salts[c] for c in ciks if c in salts}
        if "excluded" in existing or len(existing) > 1 or counts[ciks[0]] >= 3:
            continue
        if fresh_only or day >= FRESH_FROM:
            split = "fresh"
        elif existing:
            split = next(iter(existing))
        else:
            split = min(("test", "dev"), key=lambda s: chars[s])
        if existing and split not in existing:
            continue
        if split == "fresh" and not fresh_only and day < FRESH_FROM:
            continue
        if chars[split] >= target and sum(r["split"] == split for r in kept) >= 24:
            continue
        text = normalize(item["text"])
        sha = digest(text.encode())
        if sha in used_hashes:
            continue
        fingerprint = sketch(text)
        if any(similar(fingerprint, s) for s in prior_sketches):
            continue
        source_id = "edgar-" + access + "-" + digest(name.encode())[:12]
        record = dict(
            source_id=source_id,
            split=split,
            filing_date=day.isoformat(),
            accession=access,
            url=item["url"],
            path=f"edgar/{source_id}.txt",
            sha256=sha,
            eligible=True,
            cik=str(int(item["cik"])),
            issuer_family_ciks=ciks,
            issuer_name=filing["company_name"],
            exhibit_type=item["exhibit_type"],
            description=item["description"],
            filing_form=filing["form"],
            filing_index_url=filing["filing_index_url"],
            upstream_shard=item["exhibit_shard"],
            exhibit_raw_sha256=item["raw_sha256"],
            upstream_text_sha256=item["text_hash"],
            duplicate_sketch=[format(v, "016x") for v in sorted(fingerprint)],
            distribution="EDGAR public filing; SEC Webmaster FAQ, General Questions",
            text=text,
        )
        kept.append(record)
        for c in ciks:
            salts[c] = split
        counts[ciks[0]] += 1
        used_hashes.add(sha)
        prior_sketches.append(fingerprint)
        chars[split] += len(text)
    return sorted(kept, key=lambda r: (r["split"], r["source_id"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        default=RELEASE,
        help="Exclusive filing-date lower bound.",
    )
    parser.add_argument(
        "--through",
        type=date.fromisoformat,
        default=None,
        help="Inclusive filing-date upper bound.",
    )
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--exclude-manifest", action="append", default=[], type=Path)
    args = parser.parse_args()
    through = args.through or (date.today() if args.fresh else date(2026, 12, 7))
    if args.since < RELEASE or args.since >= through:
        parser.error("Expected release date <= since < through.")
    if args.fresh and not args.exclude_manifest:
        parser.error(
            "Fresh discovery requires the frozen source manifest for anti-overlap checks."
        )
    if (args.output / "edgar_manifest.jsonl").exists() or (
        args.output / "edgar"
    ).exists():
        parser.error("Choose an output without an existing EDGAR corpus.")
    args.cache.mkdir(parents=True, exist_ok=True)
    rev = index_revision(args.revision, args.cache)
    cache = args.cache / rev
    cache.mkdir(parents=True, exist_ok=True)
    inputs = find_exhibits(rev, cache, args.since)
    metadata = filing_metadata(rev, cache, {r["accession_no"] for r in inputs})
    prior = []
    for f in args.exclude_manifest:
        prior.extend(
            json.loads(line) for line in f.read_text().splitlines() if line.strip()
        )
    records = choose(inputs, metadata, args.since, through, args.fresh, prior)
    if not records or (
        not args.fresh and {r["split"] for r in records} != {"dev", "test", "fresh"}
    ):
        raise SystemExit("Insufficient eligible exhibits for requested source splits.")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        temp = Path(temporary)
        (temp / "edgar").mkdir()
        for r in records:
            (temp / r["path"]).write_text(r.pop("text"), encoding="utf-8")
            r["upstream_revision"] = rev
        manifest = "".join(
            json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records
        )
        (temp / "edgar_manifest.jsonl").write_text(manifest)
        (temp / "edgar").rename(args.output / "edgar")
        (temp / "edgar_manifest.jsonl").rename(args.output / "edgar_manifest.jsonl")
    print(dict(Counter(r["split"] for r in records)))


if __name__ == "__main__":
    main()
