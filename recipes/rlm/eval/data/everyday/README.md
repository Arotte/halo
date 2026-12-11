# Everyday contracts

Use these 60 questions to test how the model reads 40 contracts and service terms from their original publishers. Each question refers to one English-language document. Use the supplied version, including empty fields in a form.

| Document type | Count | Sources |
| --- | ---: | --- |
| Residential leases | 10 | Welsh and Scottish model contracts, Queensland forms and U.S. government housing leases |
| Gym agreements | 3 | U.S. Army recreation facilities, including after-hours access |
| Phone agreements | 2 | A Purism subscription and a Purism plan with device financing |
| Freelance agreements | 7 | Docracy, Automattic, Common Paper and The Plain Contract |
| App and website terms | 18 | Mozilla, GitHub, Automattic, 37signals and Creative Commons |

Each document has one question with a definite answer. Twenty documents also have a question that their terms do not resolve. The answer key contains 17 `yes`, 23 `no` and 20 `not_in_contract` answers. For a `no` answer, the document must contain text that rules out the claim. Use `not_in_contract` when the document leaves the question open.

## Use a question

1. Read one record from `inputs.jsonl`.
2. Open the file in its `document_path` field. The path starts in `eval/data/everyday/`.
3. Give the model the question and that document.
4. Ask for a verdict. For a `yes` or `no` answer, ask for the words from the document.
5. Compare the response with the record of the same ID in `gold.jsonl`.

Only the evaluator can use the answer key. Each reference passage has a start and an end position in the supplied text. The character positions start at 0. Include the start character. Stop before the end character. A different passage can give sufficient evidence for the same answer.

## Examine the files

Enter these commands in the `eval/` directory. The first command examines each document hash, question ID and reference passage. A network connection is unnecessary.

```sh
python -m halo_eval.build.everyday_check
```

To compare an original download with its recorded source, use the document ID and its file path.

```sh
python -m halo_eval.build.everyday_check --original DOCUMENT_ID FILE
```

## Interpret the results

App terms account for 18 of the 40 documents. The two phone agreements share a provider. The gym agreements apply to military facilities. These results apply to the supplied documents. Related housing forms and contractor agreements share clauses. Keep each family together if you make a new split.

`demo_references.json` lists three additional gym or phone documents. Their reuse rights are unresolved. Their publisher links, file hashes and question details are available for demonstrations. The public score excludes these documents.

## Sources and rights

`sources.json` gives each publisher, source address, license and SHA-256 hash for the original file and the supplied text. Some sources have a fixed version address. `notices/` contains the original license notices.

The supplied texts do not contain decorative page content or Markdown file headers. Word files retain paragraph and table text. PDF text can retain line breaks within words. Two contractor offer forms retain the publisher's sample parties. The project supplies its own questions and answer annotations.

- Contains public sector information licensed under the Open Government Licence v3.0. The Welsh Government and Scottish Government are the publishers.
- Queensland attribution is © The State of Queensland Residential Tenancies Authority 2011. Its CC BY 3.0 Australia license applies to the supplied text.
- The U.S. housing and Army forms have public-domain status in the United States under 17 USC §105.
- Keep the publisher's license, attribution and applicable share-alike terms with each document. The notices include Docracy's original MIT notice.
