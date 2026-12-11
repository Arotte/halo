# SEC contract exhibits

The package builder uses 119 contract exhibits from 94 public company filings. An exhibit is an attachment to a filing. These exhibits have the SEC type `EX-10` and come from Form 8-K reports.

The U.S. Securities and Exchange Commission (SEC) publishes the filings through EDGAR, its public filing system. Each filing came after the release of Inkling 2 Mini on 20 November 2026. The contract in a filing can have an earlier date.

| Split | Purpose | Exhibits | Filings | Company IDs | Filing dates in 2026 | Mini tokens |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| Development | Change and test the recipe. | 36 | 25 | 26 | 23 Nov to 2 Dec | 1,176,290 |
| Locked test | Measure the finished recipe on the fixed test packages. | 32 | 28 | 30 | 23 Nov to 2 Dec | 1,143,630 |
| Fresh snapshot | Test the same recipe on newer filings from different companies. | 51 | 41 | 42 | 3 to 7 Dec | 1,229,213 |

These counts refer to original exhibits. The package builder combines excerpts and inserts fictional account terms. It can make many test packages from one split.

## Find the source of an excerpt

1. Find the package ID in its split's `private/provenance.jsonl` file.
2. Find the document entry for the excerpt.
3. Look up its `source_id` in `corpus/edgar_manifest.jsonl`.
4. Open the SEC exhibit link or the local text file listed there.

An accession number identifies a filing. A Central Index Key (CIK) identifies a company in SEC records. The three splits share no accession numbers, company IDs or copies of the same source text. These checks include companies that filed together.

A further check compares the text in groups of nine tokens. It rejects documents with an estimated Jaccard similarity above 0.60. Jaccard similarity measures the fraction of groups that two texts share. The calculation counts each group once per text. The highest estimate across splits was 0.5104. The same standard clause can occur in different contracts. `corpus/edgar_audit.json` records the results, the tokenizer and the manifest hash.

## Collect the fixed source pool again

Enter the commands in `eval/`. Use Python with PyArrow and the `curl` program. Use a new output directory. The collector downloads public files and identifies each source version in its cache.

```sh
python -m halo_eval.build.edgar_sources --cache .cache/edgar --output rebuilt-corpus
```

## Collect new filings

Select the filing dates. `--since` excludes the specified date. `--through` includes it. The collector excludes the company families, filings, copies and near duplicates of texts in each exclusion manifest. To exclude training sources, add `--exclude-manifest` for each training manifest. Use the same file format.

The first command collects new source exhibits. The second builds 120 fresh packages. Replace `/path/to/tokenizer.json` with the path to the Mini tokenizer.

```sh
python -m halo_eval.build.edgar_sources --fresh --revision main --since 2026-12-02 --through 2026-12-07 \
  --exclude-manifest data/corpus/edgar_manifest.jsonl --cache .cache/edgar --output new-corpus
python -m halo_eval.build.contracts.build --split fresh --since 2026-12-02 --n 120 \
  --sources new-corpus/edgar_manifest.jsonl --tokenizer /path/to/tokenizer.json --out new-packages
```

The collector records the mirror version before it downloads files. It stops if the date range contains no eligible exhibits. With the 7 December mirror version, this example found 24 more exhibits. A check with `--n 4` built one package in each length group from those exhibits.

## Attribution and reuse

Companies supplied the original exhibits. ZipLime provides copies of the EDGAR files. The builder checks the mirror downloads and extracted text against their recorded hashes. It records a new SHA-256 hash after it standardizes spaces and line breaks. The manifest also retains the mirror's hash for the original exhibit. [Source collection](https://huggingface.co/datasets/ZipLime/sec-8k-events/tree/72de5b3b46cd51f9b6ba62cf40c70f9596f549b1)

Keep the source manifest and the package provenance records with reproduced packages. The SEC permits reuse of public filing content. The source notice identifies each issuer as the source of its exhibit text. The SEC does not endorse or verify this evaluation. [SEC permissions FAQ](https://www.sec.gov/about/webmaster-frequently-asked-questions) · [SEC dissemination policy](https://www.sec.gov/about/privacy-information) · [Source rights notice](https://huggingface.co/datasets/ZipLime/sec-8k-events/blob/72de5b3b46cd51f9b6ba62cf40c70f9596f549b1/metadata/source_licenses.yaml)
