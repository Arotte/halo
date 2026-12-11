# Halo contract evaluation

Tests whether Inkling 2 Mini can answer questions about long contract packages within a
32,768-token window, and compares reading methods: direct, truncated, fixed chunking and
the RLM agent. [docs/OVERVIEW.md](docs/OVERVIEW.md) explains the splits and the five tasks.

Run every command from this directory (`eval/`). Nothing here needs installing as a
package: `python -m halo_eval.<module>` works as is.

## Map

```
eval/
├── halo_eval/                  all the code
│   ├── agent/                  THE RLM AGENT (method "rlm")
│   │   ├── loop.py               run_rlm: the root-turn loop, turn limits, trace
│   │   ├── console.py            Console: the sandboxed Python console the root acts through
│   │   ├── prompts.py            TOOLS and GUIDE: what the root model is told
│   │   ├── tool_calls.py         parse native tool calls / fenced code; Gemini text mode
│   │   └── conform.py            optional --conform-final answer repair
│   ├── methods/                READING METHODS: run_method() picks one
│   │   ├── __init__.py           run_method dispatcher (direct, truncated, fixed, rlm)
│   │   ├── direct.py             baselines M0 (direct) and M0c (truncated)
│   │   └── fixed.py              baseline B1 (8k chunk readers + reduce)
│   ├── limits.py               the 32k window, chunk and output limits
│   ├── chat.py                 message helpers shared by agent and baselines
│   ├── models/                 MODEL ACCESS (OpenRouter)
│   │   ├── router.py             Router.call: one request, reserved, cached, retried
│   │   ├── ledger.py             Ledger: SQLite call cache and spend limit
│   │   ├── errors.py             BudgetStop, ProviderError, ...
│   │   ├── tokenizer.py          MiniTokens: Mini token counts and chunking
│   │   └── reconcile.py          CLI: fetch saved charges (no model calls)
│   ├── datasets/               LOADING ITEMS
│   │   ├── __init__.py           load_items: contract packages + public suites
│   │   └── external.py           prompts and answer decoding for the ten public suites
│   ├── scoring/                SCORERS (offline)
│   │   ├── contracts.py          contract scorer (R1, R2, C1, C3, C6)
│   │   ├── external.py           public-suite scorer
│   │   └── vendor/               upstream IFEval, BFCL and OOLONG checkers
│   ├── build/                  OFFLINE DATASET BUILDERS (not needed to run the eval)
│   │   ├── contracts/            build, validate, contamination, readability panel
│   │   ├── external/             rebuild and verify the public suites
│   │   ├── edgar_sources.py      collect SEC EDGAR source exhibits
│   │   └── everyday_check.py     audit the everyday contracts
│   ├── paths.py                where data/ and ../runs live
│   ├── run.py                  CLI: run one model + method   (the runner)
│   ├── report.py               CLI: score a run and reconcile its cost
│   ├── dataset.py              CLI: check, show, score, build a fresh split
│   └── explorer.py             CLI: build the offline HTML explorer
├── data/                       frozen data (inputs, gold answers, sources)
│   ├── contracts/{dev,test,fresh}/   the long contract packages (gold in private/)
│   ├── external/               the ten public benchmark suites
│   ├── everyday/               40 everyday consumer and freelance contracts
│   └── corpus/                 SEC EDGAR source passages
├── tests/                      unit tests (no network, no model calls)
├── docs/                       guides: OVERVIEW, RUNNER, MODEL-CALLS, CONTRACT-SCORING
└── SHA256SUMS                  hashes of the frozen files
```

Run results live outside `eval/`, in `../runs/`.

## Commands

| Task | Command | Model calls |
| --- | --- | --- |
| Check the frozen files | `python -m halo_eval.dataset check` | none |
| Show one package | `python -m halo_eval.dataset show --split dev --bin 8192` | none |
| Run a model and method | `python -m halo_eval.run --model mini --method rlm --output ../runs/NAME --max-cost-usd 0.10 --tokenizer-dir DIR --env-file ../../.env ...` | yes, paid |
| Score a run, with cost | `python -m halo_eval.report --output ../runs/NAME` | none |
| Score a predictions file | `python -m halo_eval.dataset score --split dev --predictions FILE` | none |
| Build the explorer page | `python -m halo_eval.explorer` | none |
| Run the tests | `python -m unittest discover -s tests -t .` | none |

[docs/RUNNER.md](docs/RUNNER.md) has every runner option, the budget rules and the RLM limits.
[docs/MODEL-CALLS.md](docs/MODEL-CALLS.md) covers single requests and cost.

## How a run flows

`run.py` loads items with `datasets.load_items`, then for each contract question calls
`methods.run_method(method, item, ask, tokenizer)`. For `rlm`, an input that fits the
window goes direct; anything longer goes to `agent.run_rlm`, which drives the root model
through `agent.Console`. Every model request goes through `models.Router.call`, which
reserves spend in the `models.Ledger` before sending and caches the reply. `report.py`
then scores the saved answers with `scoring/` and reconciles the charges.
