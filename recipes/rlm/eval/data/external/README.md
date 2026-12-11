# Public benchmark tests

Use these ten tests to measure model performance on public data. They contain 1,670 input records. The runner withholds one MMLU-Pro item about weapon deployment. It reports scores for the 1,669 eligible records and shows the number withheld. Keep these records out of training.

| Test | Records | What the model must do | What to score |
| --- | ---: | --- | --- |
| OOLONG TREC | 50 | Classify and count entries in long texts. There are ten questions at each of five lengths from 1k to 16k tokens. | Use the official scorer for each answer type. |
| OOLONG-Pairs | 20 | Find all pairs of user IDs that satisfy a condition in an 8k-token text. | Compare the predicted set with the reference set. |
| RULER S-NIAH | 50 | Find one number in a text. Half the texts contain noise. Half contain essays. | Compare the answer with the reference number. |
| CUAD | 50 contracts | Find clauses of ten specified types in each contract. This gives 500 decisions. | Match predicted and reference passages by character position. |
| ContractNLI | 100 | Select one label for each statement about a nondisclosure agreement. The three labels mean that the agreement supports, contradicts or does not mention the statement. | Compare the label with the reference answer. The answer key gives the positions of the supporting text. |
| LexGLUE unfair-ToS | 200 | Identify unfair terms in sentences. A sentence can have more than one label. | Compare all applicable labels. The selection contains 21 sentences with an unfairness label. |
| IFEval | 300 | Follow the instructions in a prompt. | Use the official strict and loose checks with the supplied instruction IDs and arguments. |
| MMLU-Pro | 300 | Select one of the original answers. Each of 14 subjects has 21 or 22 questions. | Compare the selected answer with the reference answer. |
| GSM8K | 300 | Calculate the answer to a mathematics problem. | Compare the final number with the reference number. |
| BFCL v3 | 300 | Select a function and supply its arguments. Four Python function-call categories have 75 cases each. | Use the official checker for the structure of the call. |

The RULER source uses the Qwen-3 tokenizer to measure its 8k texts. Each CUAD clause type occurs in five or more selected contracts. ContractNLI contains 34 `Entailment`, 33 `Contradiction` and 33 `NotMentioned` answers. The first OOLONG-Pairs answer contains 496 pairs. A check of these pairs confirmed the correct source text.

## Read the files

Open the test folder under `external/data/`. Each compressed file contains one JSON record per line.

- Send the contents of `inputs.jsonl.gz` to the model, one item at a time.
- Keep `gold.jsonl.gz` for the evaluator. Use the record ID to match each answer to its input.
- Use the score definition in `data/external/manifest.json`. The supplied Python program examines the dataset files. Use the report command to score saved model responses. It runs the original checks for IFEval, BFCL and OOLONG. [Run and score the evaluation](../RUNNER.md)

The manifest also gives the source split, counts, sampling method, source credits and license. The selection uses SHA-256 hashes to select records in each group. A hash identifies the content of a file. `source_ids.json` lists the selected record IDs or original row numbers. `sources.json` gives the source versions, download addresses and file hashes.

## Examine or generate the data

Enter the commands in the `eval/` directory. Use this command to examine the local files.

```sh
python -m halo_eval.build.external.verify_subset
```

To generate the files again, install PyArrow. Make sure `curl` is available. Allow about 90 MB for the source cache. Use a new output directory.

```sh
python3 -m pip install 'pyarrow>=14'
python -m halo_eval.build.external.build --cache .cache/external-eval --output scratch/external
```

To generate one test, add its ID with `--suite`, for example `--suite s_niah`. To use a complete local source cache, add `--offline`.

## Share the data

Keep each source's license and attribution with its records. Read the source terms for exam questions and other third-party material. The source manifest and builder let a recipient reconstruct each test. The `data/external/licenses/` directory contains the Apache-2.0 license and the original GSM8K MIT notice.

For a public release, do not include `data/external/data/s_niah/inputs.jsonl.gz`. The RULER release gives no specific permission for publication of the essays. Include the builder, source manifest and record selection so users can reconstruct those inputs locally.
