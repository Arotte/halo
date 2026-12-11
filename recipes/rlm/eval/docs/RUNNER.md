# Run and score the evaluation

Use this runner to compare how a model reads the same questions. Each run uses one model, one reading method and one sampling seed.

## Run one development question

Start in `eval/`. Use Python 3.12 and curl. Create a Python environment for the runner and its local scorers.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab
```

The last command downloads the sentence tokenizer for IFEval. After setup, scoring saved answers uses no network connection.

Save `tokenizer.json` and `chat_template.jinja` from the pinned Mini release in one directory. The runner checks both files before use. [Pinned Mini release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6)

Set `MINI_TOKENIZER_DIR` to the directory that contains those files. The example reads the OpenRouter key from `../../.env`.

```sh
python -m halo_eval.run --eval-root . --tokenizer-dir "$MINI_TOKENIZER_DIR" \
  --env-file ../../.env --output ../runs/dev-example --max-cost-usd 0.10 \
  --model mini --method direct --seed 17 --split dev --section core \
  --only f334000881433ad5/R1
```

The default test uses locked contract packages through 128k tokens and the ten public suites. Use `--split test --section all` and omit `--only`. Use a new output directory for this comparison. Keep that directory and its spending limit for every model and method in the comparison.

Use `--full` to include the 512k contract packages. The plan reports these separately. The development and fresh settings change the contract packages. Use `--section core` to select those packages alone. The everyday collection and optional readability judges have separate procedures.

## Select a reading method

| Method | What the model receives | Model calls per document question |
| --- | --- | --- |
| `direct` (M0) | The whole document and question in one message. | One. |
| `fixed` (B1) | Each reader gets the question and one consecutive chunk of up to 8,192 Mini tokens. A final request gets the question and all reader notes in order. | One per chunk, plus one final call. |
| `rlm` (M1) | Short inputs use direct reading. For longer inputs, a root model receives the question, the document length and the first 320 characters. | One for direct reading. Otherwise, up to ten root calls and six reader calls. |

| `truncated` (M0c) | The start of the package, cut so the prompt and reserved output fit 32,768 Mini tokens, then the question. A note marks the cut. | One. |

For RLM, the full prompt and reserved output must fit within 32,768 Mini tokens for direct reading. The same limit applies to each root turn. The bounds use the published Mini tokenizer for all models.

The root can search, split or inspect text through a restricted Python console. It can ask the same model to read a selected excerpt. A reader receives at most 8,192 input tokens and can produce up to 512 tokens. Only the root can call a reader. To submit an answer, the root uses `FINAL(...)`. An item which reaches a limit without a final answer receives an empty answer.

The console retains variables between turns. It supports literal searches, character offsets, slices, small loops and JSON values. Each action can print up to 4,800 characters. Search work is limited to 48 full-document scans or their equivalent in shorter spans. The trace records the root turns, tool actions, reader requests and inspected ranges. A match offset alone adds no inspected text.

Gemini Flex uses the native tool interface on the first turn. The runner returns the action and console output as text. Gemini sends subsequent actions as Python code blocks. This avoids empty responses that the provider returned after native tool results. Both interfaces use the same console, reader and limits.

Fixed chunks cover the document once, without overlap. Each reader can produce up to 384 tokens. At a chunk boundary, the reader also receives the preceding document ID if the source has document headings. If all notes exceed the final context limit, the runner shortens each note and records that change.

Each method applies to the core contracts, OOLONG, S-NIAH, CUAD and ContractNLI. The remaining public suites always use their standard direct prompts.

## Set output limits inside the window

Mini counts hidden reasoning against each output limit. In the 8 December base run, most Mini answers and fixed-chunk notes that stopped early spent the limit on reasoning. These options change the limits without changing the 32,768-token window. A larger answer or root limit leaves less room for input in that window.

| Option | Applies to | Base-run value |
| --- | --- | ---: |
| `--answer-tokens` | Contract answers: direct, truncated, fixed final request | 1,024 or 2,048 |
| `--root-tokens` | Each RLM root turn on contract questions | Same as the answer limit |
| `--map-tokens` | Each fixed-chunk reader | 384 |
| `--reader-tokens` | Each RLM reader | 512 |
| `--effort` | Reasoning effort for every request in the run | `low` for Mini |

`--window` sets a smaller context window for `truncated` and `rlm`, between 2,048 and 32,768 tokens. The RLM sends an input to direct reading only when it fits that window. Each root turn and each reader request, input and output together, stays inside it. `--conform-final` converts, for every method, a number string such as `"6"` in a field the response schema types as `integer`, and wraps a single object when the schema asks for a list. The RLM applies it at FINAL; the other methods apply it to the JSON answer. The trace records each change.

Give a run with changed settings its own `--arm-suffix`, so its results stay separate from the base run.

The console accepts `import re`, `import json` and `import math` as no-ops. It accepts `FINAL(answer=...)` and `llm_query(question=..., start=..., end=...)`. It also accepts `replace`, `lower`, `upper`, `strip`, `startswith` and `endswith` on text and document slices, and list concatenation such as `items = items + [x]`. Unsupported code returns an error that names the unsupported part. The tool description lists the console operations. With two root turns left, the feedback asks the root to submit its best supported answer.

## Compare models and record cost

Use `--model mini` for Inkling 2 Mini on DeepInfra. Mini uses low reasoning effort. Output limits include reasoning and visible text. Use `--model frontier` for Gemini 2.5 Flash-Lite through Google AI Studio. The runner requests the Flex tier for Gemini. Both profiles disable provider fallback.

Use `--model luna` for GPT-6 Luna through the OpenAI API directly, on the Flex tier with low reasoning effort. It reads `OPENAI_API_KEY` from the same env file. OpenAI reports token counts but no charge, so the ledger computes each charge from the counts at the listed standard prices ($0.20 input, $0.02 cached input and $1.00 output per million tokens). The real Flex charge can be lower. OpenAI chooses its own sampling settings for this model, and the runner sends no seed. Keep an OpenAI run in its own output directory, so it has its own spending limit.

| Price limit per million tokens | Input | Output |
| --- | ---: | ---: |
| Mini | $0.075 | $0.30 |
| Gemini Flex | $0.05 | $0.20 |

The default seed is 17. To measure variation, run each selected seed as a separate command. A comparison with one seed gives no measure of that variation.

The published estimate of about $3 covers one direct Mini pass. Each fixed reader and each interactive RLM turn can add a charge. The runner reserves funds before each request. It releases the unused amount when OpenRouter returns the charge. An uncertain request keeps its reservation until someone checks the charge. [Estimates and unit prices](MODEL-CALLS.md)

If OpenRouter rejects a request because of a rate limit, or the connection fails before dispatch, start the same run again. The new run can retry that request with one shared reservation. The ledger keeps the earlier attempt and its error. Other rejected requests keep their error until you correct the request.

The output directory contains `ledger.sqlite`. It stores the inputs, answers, traces and provider charges. Repeat the same command to continue a run. Completed items and identical paid requests can be reused. The comparison charges each paid request once, even when two methods use the same answer.

If a response omits its usage, the runner saves the response and generation ID. To look up its charge, run the command below. This command uses only OpenRouter's generation metadata endpoint. It makes no model calls. The report keeps a separate reservation for each charge that OpenRouter cannot yet confirm.

```sh
python -m halo_eval.models.reconcile --output ../runs/dev-example --env-file ../../.env
```

OpenRouter confirms a zero model charge for an explicit empty-response error. The runner can retry that error on resume. A legacy response that lost its body and ID retains its original reservation. A separately authorized replacement has its own reservation. [OpenRouter billing](https://openrouter.ai/pricing)

Gemini can report `MALFORMED_FUNCTION_CALL` with an empty answer and an error finish. If the request used only text and client-side functions, the runner scores the answer as invalid and preserves the receipt. It checks the charge by generation ID. If OpenRouter reports that the generation does not exist, the runner records $0 under zero completion insurance. The reconciliation command checks these receipts again for a provider-confirmed charge. [OpenRouter zero completion insurance](https://openrouter.ai/docs/guides/features/zero-completion-insurance)

Gemini can also stop because of its recitation filter. When the provider reports `RECITATION`, an error finish, zero completion tokens and a $0 charge, the runner records a blocked answer. The scorer receives an empty answer. The private ledger retains the provider response.

## Read the results

Score the saved responses using the same split and output directory. The following command scores the development example without making model calls.

```sh
python -m halo_eval.report --eval-root . --output ../runs/dev-example --split dev --arm mini-direct-s17-dev
```

Open `report.md` in the output directory. It shows the number of questions completed, the scores and the charges. Use `report.json` for analysis. An incomplete run can have a report. Check the completed count before comparing scores.
