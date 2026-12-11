# Halo contract evaluation

This evaluation tests whether Inkling 2 Mini can answer questions about a contract package. Most tasks require the model to quote the words that give the answer. A **package** is a group of documents about one transaction. Each package contains five questions and the documents needed to answer them.

The long packages combine text from public filings with fictional account terms. Those terms give each question a known answer. Two other sets use existing contracts and public benchmark questions.

## Open your first package

1. Open a terminal in `eval/`.
2. Check the files.

   ```sh
   python -m halo_eval.dataset check
   ```

3. Show the questions for one short development package.

   ```sh
   python -m halo_eval.dataset show --split dev --bin 8192
   ```

4. Add `--full` to the same command to show the documents.

These commands use Python 3 and run on your computer. They make **zero model calls**.

## Select a split

A **split** is a group of packages for one stage of the evaluation. All three splits use the same five tasks. Each split uses different source filings and companies.

| Split | When to use it | 8k | 32k | 128k | 512k | Packages | Questions |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Development (`dev`) | Use this split while you change the prompt, agent or training settings. | 27 | 27 | 26 | 0 | 80 | 400 |
| Locked test (`test`) | Select the final settings first. Compare the models on these same packages. | 40 | 40 | 40 | 40 | 160 | 800 |
| Fresh filing snapshot (`fresh`) | Keep the settings fixed. Test the models on packages from newer filings. | 30 | 30 | 30 | 30 | 120 | 600 |

The four length columns count **packages**. A token is a unit of text that the model reads. The target lengths are 8,192, 32,768, 131,072 and 524,288 tokens. Each package is within 1% below its target. For example, 40 locked packages at 512k give 200 questions. The development split stops at 128k to keep repeated tests shorter.

The development and locked filings cover 23 November through 2 December 2026. The fresh snapshot uses filings from 3 through 7 December. You can repeat the test with this snapshot. You can also build a new snapshot from later filings.

## What do the five tasks test?

| Task | Question the model must answer |
| --- | --- |
| R1 · Find a term | How many business days does the account allow for this action? |
| R2 · Find all fees | Which fees apply, how much is each fee, and where does each amount appear? |
| C1 · Answer or abstain | Do the terms support yes or no, or does the account have no term that answers the question? |
| C3 · Find risks | Which of the six risk rules apply, and which clauses support those findings? |
| C6 · Compare documents | Which document sets the cancellation period for this customer on the specified date? |

C6 is the cross-reference task called R3 in the evaluation plan. The instructions for each question specify the answer fields.

## Where to go next

| What you need | Guide |
| --- | --- |
| Run Mini or Gemini, choose a reading method, set a budget and score the results | [Run and score the evaluation](RUNNER.md) |
| Send one request to Mini or estimate the cost | [Model calls and cost](MODEL-CALLS.md) |
| Prepare model input, score answers, or rebuild the long packages | [Contract scoring and files](CONTRACT-SCORING.md) |
| Test the model on 40 existing consumer and freelance documents | [Everyday contracts](../data/everyday/README.md) |
| Use the ten public tests, including CUAD clause extraction | [Public benchmarks](../data/external/README.md) |
| Trace a passage to a public filing | [SEC contract sources](../data/corpus/edgar_sources.md) |
| Browse every package, question, gold answer and saved prediction in one offline page | Run `python -m halo_eval.explorer` and open `eval-explorer.html` |

The local bundle includes reference answers. Give the model only the question, its required fields, any risk rules, and the package documents. Before you publish the data, check the source terms in the three source guides. The RULER essay input has restrictions on reuse.
