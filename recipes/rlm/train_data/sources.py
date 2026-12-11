"""Collect the EDGAR distractor documents for the training split.

    python -m train_data.sources --since 2026-09-30 --cache .cache/edgar --output train_data/corpus

Needs network access to huggingface.co (the public ZipLime/sec-8k-events mirror of SEC
filings), curl and pyarrow. No credentials. Run it on a machine that can reach the mirror.

This uses the evaluation collector (halo_eval.build.edgar_sources) for download, checksums,
normalisation, de-duplication and the issuer rules. It changes two things:
  - Exhibit types: the evaluation reads only EX-10 (material contracts). Training also reads
    EX-3 (charters, bylaws) and EX-4 (indentures, notes, warrants), so the distractors are more
    varied. The mirror lists EX-3 and EX-4 but has no text for them (text_status
    "not_requested": it extracts only EX-10, EX-16 and EX-99). So this file downloads them
    from sec.gov at the URL the mirror gives, caches the HTML, records its sha256 and turns it
    into plain text. SEC asks automated clients for a User-Agent with a contact address:
    give it with --sec-user-agent or HALO_SEC_USER_AGENT. --no-sec-download skips them.
  - Split: every kept filing is labelled "train". The collector's own exclusion rules
    (--exclude-manifest) refuse every filing in the evaluation corpus, every filing from an
    issuer family in it, exact duplicates (sha256) and near duplicates (MinHash sketch).
  - Dates: the evaluation keeps only filings after the Mini release (20 Nov). For distractors
    that rule is not needed (the answers are in the planted contract, never in the filing),
    so training may use older filings too. The exclusion rules above still apply to every
    filing, whatever its date, and train_data.guard checks the result again.
  - Size: the collector stops at about 5 million characters per call. This file calls it once
    per week of filings, adding each week's picks to the exclusion list, until --max-sources.
"""

import argparse
import html
from html.parser import HTMLParser
import os
import subprocess
import time
from collections import Counter
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

import pyarrow.compute as pc
import pyarrow.parquet as pq

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

from halo_eval.build import edgar_sources as edgar  # noqa: E402

EXHIBIT_PREFIXES = ("EX-10", "EX-3", "EX-4")
LEGAL = re.compile(edgar.AGREEMENT.pattern[:-3] + r"|bylaws|by-laws|certificate of incorporation|"
                   r"articles of incorporation|certificate of designations?|warrant)\b", re.I)
EVAL_MANIFEST = EVAL / "data" / "corpus" / "edgar_manifest.jsonl"
SEC_PREFIX = "https://www.sec.gov/Archives/edgar/data/"
SEC_DELAY = 0.15  # SEC allows at most 10 requests per second; stay well under it.
DEFAULT_USER_AGENT = "halo-train-data research@example.org"


class _Text(HTMLParser):
    """HTML to plain text: block elements end a paragraph, scripts and styles are dropped."""

    BLOCK = {"p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6",
             "center", "blockquote", "pre", "hr", "title", "ul", "ol", "dl", "dt", "dd"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "head"):
            self.skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "head"):
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data.replace("\xa0", " "))


# EDGAR wraps some exhibit files in SGML filing tags: <TYPE>EX-3.1 <SEQUENCE>2 <FILENAME>ex3-1.htm
# <DESCRIPTION>EX-3.1 <TEXT> ... </TEXT>. They are filing metadata, not part of the document.
SGML_HEAD = re.compile(r"\A\s*(?:<DOCUMENT>\s*)?<TYPE>.*?<TEXT>", re.I | re.S)
SGML_TAIL = re.compile(r"</TEXT>\s*(?:</DOCUMENT>\s*)?\Z", re.I)
# The same header after conversion, for files where the tags were not at the very start.
HEADER_LINE = re.compile(r"\A\s*EX-\d+(?:\.\w+)*\s+\d+\s+\S+\.(?:htm|html|txt)\b[^\n]*\n+", re.I)


def html_to_text(raw):
    """Plain text from an EDGAR exhibit (HTML or plain .txt). Paragraphs are split by blank lines."""
    body = raw.decode("utf-8", errors="replace")
    head = SGML_HEAD.match(body[:5000])
    if head:
        body = SGML_TAIL.sub("", body[head.end():])
    if "<" not in body[:2000] and "<html" not in body.lower():
        text = html.unescape(body)
    else:
        parser = _Text()
        parser.feed(body)
        parser.close()
        text = "".join(parser.parts)
    return HEADER_LINE.sub("", text.lstrip(), count=1)


def sec_download(url, cache, user_agent):
    """Cached GET of an EDGAR archive file. Returns the bytes, or None if SEC refused it."""
    if not url.startswith(SEC_PREFIX):
        return None
    dest = cache / "sec" / (hashlib.sha256(url.encode()).hexdigest()[:32] + ".raw")
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(".part")
        done = subprocess.run(["curl", "-fsSL", "--retry", "2", "--retry-delay", "2", "--connect-timeout", "12",
                               "--max-time", "120", "-A", user_agent, url, "-o", str(part)], check=False)
        time.sleep(SEC_DELAY)
        if done.returncode != 0:
            part.unlink(missing_ok=True)
            return None
        part.replace(dest)
    return dest.read_bytes()


def fill_from_sec(row, cache, user_agent):
    """Put downloaded text into a mirror row that has none. Returns False if the download failed."""
    raw = sec_download(row["url"], cache, user_agent)
    if raw is None:
        return False
    text = html_to_text(raw)
    row["text"] = text
    row["raw_sha256"] = edgar.digest(raw)
    row["text_hash"] = edgar.digest(text.encode())
    row["text_status"] = "downloaded from sec.gov"
    return True


def find_exhibits(revision, cache, earliest, user_agent=None):
    """edgar.find_exhibits, with more exhibit types. Prints why exhibits were dropped.

    With user_agent, EX-3 and EX-4 rows that the mirror has no text for (and that were
    accepted after `earliest`) are downloaded from sec.gov. Without it they are dropped.
    """
    found = []
    dropped = Counter()
    for entry in reversed(edgar.list_shards("exhibits", revision, cache)):
        path = edgar.shard(entry, revision, cache)
        table = pq.read_table(path, columns=edgar.EXHIBIT_COLUMNS)
        last = pc.max(table["accepted_at"]).as_py()
        if last and last.date() < earliest - timedelta(days=7):
            break
        keep = pc.starts_with(table["exhibit_type"], EXHIBIT_PREFIXES[0])
        for prefix in EXHIBIT_PREFIXES[1:]:
            # "EX-3" must not match "EX-31" (certifications): require the dot or the end.
            keep = pc.or_(keep, pc.match_substring_regex(table["exhibit_type"], "^" + re.escape(prefix) + r"(\.|$)"))
        for row in table.filter(keep).to_pylist():
            kind = row["exhibit_type"].split(".")[0]
            accepted = row["accepted_at"].date() if row["accepted_at"] else None
            if (row["text_status"] == "not_requested" and kind != "EX-10" and user_agent
                    and accepted and accepted > earliest):
                if not fill_from_sec(row, cache.parent, user_agent):  # downloads outlive a revision
                    dropped[kind, "sec.gov download failed"] += 1
                    continue
            body = row["text"] or ""
            if row["text_status"] not in ("read", "downloaded from sec.gov"):
                dropped[kind, "no text in mirror" if user_agent else "no text in mirror (download off)"] += 1
            elif len(body) < 5000:
                dropped[kind, "under 5,000 characters"] += 1
            elif not LEGAL.search(body[:5000]):
                dropped[kind, "no legal heading"] += 1
            elif not row["url"].startswith("https://www.sec.gov/Archives/edgar/data/"):
                dropped[kind, "not an EDGAR URL"] += 1
            else:
                if edgar.digest(body.encode()) != row["text_hash"]:
                    raise ValueError(f"Exhibit text hash mismatch: {row['exhibit_id']}")
                row["exhibit_shard"] = entry["path"]
                found.append(row)
    print("exhibits kept for selection:", dict(Counter(r["exhibit_type"].split(".")[0] for r in found)))
    print("exhibits dropped:", {f"{k} {why}": n for (k, why), n in sorted(dropped.items())})
    return found


def select_weekly(inputs, metadata, since, through, prior, max_sources):
    """Run the evaluation collector's choose() week by week, newest first."""
    # The collector refuses filings on or before the Mini release; lift that date rule only.
    edgar.RELEASE = min(edgar.RELEASE, since)
    records = []
    end = through
    while end > since and len(records) < max_sources:
        start = max(since, end - timedelta(days=7))
        week = edgar.choose(inputs, metadata, start, end, True, prior + records)
        records += week[: max_sources - len(records)]
        print(f"filings after {start} through {end}: {len(week)} kept, {len(records)} in total", flush=True)
        end = start
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--since", type=date.fromisoformat, default=date(2026, 9, 30),
                    help="Exclusive lower bound on the filing date.")
    ap.add_argument("--through", type=date.fromisoformat, default=None, help="Inclusive upper bound (default today).")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--max-sources", type=int, default=400, help="Stop after this many filings.")
    ap.add_argument("--sec-user-agent", default=os.environ.get("HALO_SEC_USER_AGENT", DEFAULT_USER_AGENT),
                    help="User-Agent for sec.gov downloads (SEC asks for a contact address).")
    ap.add_argument("--no-sec-download", action="store_true",
                    help="Do not download EX-3/EX-4 text from sec.gov; use only text in the mirror.")
    ap.add_argument("--exclude-manifest", action="append", type=Path, default=[EVAL_MANIFEST],
                    help="Source manifests to exclude. The evaluation corpus is always excluded.")
    args = ap.parse_args()
    through = args.through or date.today()
    if args.since >= through:
        ap.error("--since must be before --through.")
    if (args.output / "edgar_manifest.jsonl").exists():
        ap.error("Choose an output without an existing corpus.")
    args.cache.mkdir(parents=True, exist_ok=True)
    rev = edgar.index_revision(args.revision, args.cache)
    cache = args.cache / rev
    cache.mkdir(parents=True, exist_ok=True)
    inputs = find_exhibits(rev, cache, args.since, None if args.no_sec_download else args.sec_user_agent)
    metadata = edgar.filing_metadata(rev, cache, {r["accession_no"] for r in inputs})
    prior = []
    for f in dict.fromkeys(args.exclude_manifest):
        prior.extend(json.loads(line) for line in f.read_text().splitlines() if line.strip())
    records = select_weekly(inputs, metadata, args.since, through, prior, args.max_sources)
    if not records:
        raise SystemExit("No eligible training exhibits. Is the mirror updated past --since?")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as temporary:
        temp = Path(temporary)
        (temp / "edgar").mkdir()
        for r in records:
            r["split"] = "train"
            r["text_source"] = "sec.gov download" if r["exhibit_type"].split(".")[0] != "EX-10" else "mirror"
            # Bytes, not write_text: on Windows write_text turns "\n" into "\r\n" and breaks the sha256.
            (temp / r["path"]).write_bytes(r.pop("text").encode("utf-8"))
            r["upstream_revision"] = rev
        (temp / "edgar_manifest.jsonl").write_bytes(
            "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records).encode("utf-8"))
        (temp / "edgar").rename(args.output / "edgar")
        (temp / "edgar_manifest.jsonl").rename(args.output / "edgar_manifest.jsonl")
    dates = sorted(r["filing_date"] for r in records)
    print(len(records), "training sources", dict(Counter(r["exhibit_type"].split(".")[0] for r in records)),
          "filed", dates[0], "to", dates[-1], "characters", sum((args.output / r["path"]).stat().st_size for r in records))


if __name__ == "__main__":
    main()
