# Score a contract answer

Use this guide for the development, locked and fresh splits. Run the commands from the top-level `eval/` directory. The scorer runs on your computer. It reads saved model answers. It makes zero model calls.

## Prepare an answer file

1. Select a package from `data/contracts/<split>/catalog.jsonl`.
2. Open the compressed input file listed in its `path` field.
3. Give the model its documents and one question. Include the answer fields and any risk rules for that question.
4. Save each prediction as one JSON object per line. Use one file for each model, method and sampling seed.

Each line must contain the package `id`, the `task` and the model's `answer`. A sampling seed is a number that controls random choices during generation. This example shows the file format for an empty risk list. Replace the example ID with a package ID.

```json
{"id":"replace-with-package-id","task":"C3","answer":[]}
```

The scorer matches each line to a reference answer in `private/gold.jsonl`. A missing prediction scores zero. An unknown ID or a repeated ID and task stops the check.

```sh
python -m halo_eval.dataset score --split dev --predictions predictions.jsonl
```

## How the scorer calculates the score

Each prediction must have the fields specified in its question. A quote must occur in the cited document and contain 400 characters or fewer. The scorer allows differences in spaces and line breaks. A fabricated or overlong quote gives the whole question a score of zero.

| Task | Rule for credit |
| --- | --- |
| R1 | The number of business days and the document must match. The quote must give the deadline for that action. |
| R2 | For each fee, give its name, amount, document and quote. The scorer gives partial credit for a correct subset. |
| C1 | Match the reference verdict. For yes or no, cite the supporting clause. For `not_in_contract`, set the document and quote to `null`. Include a short explanation for each verdict. |
| C3 | Match a risk rule to the clause that shows the risk in the correct document. The scorer measures severity accuracy independently. |
| C6 | Match the governing document, period and quote. Identify the effective rider, or use `null` when no rider overrides the original term. |

R2 and C3 use **F1**. Each correct match counts one time. Extra findings and missed findings reduce the score. For example, one correct finding out of two required findings gives F1 of ⅔ if there are no extra findings. An empty list receives full credit when the reference list is empty.

For the primary C3 result, the scorer counts matches, extra flags and missed flags across each length group. It calculates F1 for each group. It averages the 32k, 128k and 512k scores with equal weight. Report the false-flag rate on risk-free packages alongside F1. The locked split has 52 risk-free packages and 52 packages with no effective override. The two groups can overlap.

C1 verdict scores require a nonempty explanation. Readability has its own assessment. The locked split reserves 100 C1 questions for two model judges and 30 of those questions for a blind human review. The five C1 control questions contain a plausible answer for a different account. The model must abstain on those questions.

## Read or reproduce a package

The catalog records each package length and hash. A hash identifies the contents of a file. For the measured package text, put `[Document ID]` and a newline before each document body. Keep the document order. Put two newlines between documents. The model prompt and model output increase the token count.

Each split keeps its source records and reference answers in `private/`. Keep the locked split outside training and prompt selection. The same split can reuse source exhibits. Use the package as the unit when you compare results.

The builder uses tokenizers 0.22.2 and the vocabulary for the Mini revision in the command below. Use a new directory for each build.

```sh
python3 -m pip install -r requirements.txt
curl -fLsS https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6/tokenizer.json -o /tmp/halo-mini-tokenizer.json
python -m halo_eval.build.contracts.build --split test --sources data/corpus/edgar_manifest.jsonl --tokenizer /tmp/halo-mini-tokenizer.json --out rebuilt-test
python -m halo_eval.build.contracts.validate --data rebuilt-test --sources data/corpus/edgar_manifest.jsonl --tokenizer /tmp/halo-mini-tokenizer.json --out validation.json
```

Use the next command to collect other filings and build a fresh split. The collector excludes the sources in the frozen set. It requires filings later than the specified date.

```sh
python -m halo_eval.dataset fresh --since 2026-12-02 --n 120 --cache .cache/edgar --tokenizer /tmp/halo-mini-tokenizer.json --out new-fresh
```

When training records are available, compare them with the test data. The checker finds shared source IDs, text that is the same and documents with small differences. It can miss a short passage inside a longer document.

```sh
python -m halo_eval.build.contracts.contamination --eval data/contracts/test data/contracts/fresh data/everyday data/external/data/*/inputs.jsonl.gz --train sft.jsonl rl.jsonl --out training-overlap.json
python -m unittest discover -s tests -t .
```
