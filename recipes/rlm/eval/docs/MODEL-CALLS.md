# Model calls and cost

A **call** is one request to a model. Reading the files, checking their hashes and scoring saved answers require zero calls.

## Send one development question

The example file contains a complete 8k development package and one R1 deadline question. Its package ID is `f334000881433ad5`. The request specifies base Inkling 2 Mini on DeepInfra through OpenRouter. It disables provider fallback and sets unit price limits.

Run this command from `eval/` on the project computer. The parentheses limit the exported key to the shell that sends the request. Use curl 8.3 or later. The response contains the answer in `choices[0].message.content` and the charge in `usage.cost`.

```sh
(
  . ../../.env
  export OPENROUTER_API_KEY
  curl --silent --show-error --fail-with-body --max-time 90 \
    --variable %OPENROUTER_API_KEY \
    --expand-header 'Authorization: Bearer {{OPENROUTER_API_KEY}}' \
    --json @docs/examples/inkling-dev-request.json \
    https://openrouter.ai/api/v1/chat/completions
)
```

[Open the request body](examples/inkling-dev-request.json)

The request sets `reasoning.effort` to `low` and `max_tokens` to 1,024. The latter limits reasoning and visible output **together**. The request sets `reasoning.exclude` to `true` to remove reasoning text from the response. OpenRouter still charges for reasoning tokens.

DeepInfra controls reasoning by effort for this model. In a short test, OpenRouter accepted `reasoning.max_tokens: 1`. The response used 62 reasoning tokens. Use the top-level output limit to control output cost. Allow sufficient tokens for the answer. Some tasks, such as listing hundreds of pairs, require a larger limit than the example. [OpenRouter reasoning controls](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) · [DeepInfra model details](https://deepinfra.com/thinkingmachines/Inkling-2-Mini)

## Count direct calls

Direct reading sends the whole input in one request per question. The table assumes one model and one sampling seed. Each CUAD request asks about all ten clause types in one contract.

| Inputs | Direct calls |
| --- | ---: |
| Development packages | 400 |
| Locked packages | 800 |
| Fresh packages | 600 |
| Everyday contracts | 60 |
| Ten public benchmarks, including CUAD | 1,670 |
| **All supplied sets** | **3,530** |

One request per CUAD clause type adds 450 calls. The optional readability comparison adds 400 judge calls for one pair of models. Two judges each compare 100 pairs in both presentation orders. The human review uses 30 of the same pairs.

## Estimate the charge

On 8 December 2026, DeepInfra listed these prices per million tokens. Uncached input cost $0.075, cached input cost $0.015, and output cost $0.30. [OpenRouter provider prices](https://openrouter.ai/api/v1/models/thinkingmachines/inkling-2-mini/endpoints)

The estimates use uncached input, an average of 512 billed output tokens per request, and zero retries. The input estimate includes the documents, questions, answer formats, risk rules and prompt formatting. The estimates exclude optional judges. Prices and actual output lengths can change. For an uncached run, multiply each token count in millions by its unit price. Add the input and output charges.

| Direct run | Calls | Estimated input tokens | Estimated cost |
| --- | ---: | ---: | ---: |
| Locked contracts alone, one seed | 800 | 139.17 million | $10.56 |
| Locked contracts and public benchmarks, one seed | 2,470 | 141.03 million | $10.96 |
| Plan's default base-model test, one seed | 2,270 | 36.30 million | $3.07 |
| All supplied sets, one seed | 3,530 | 268.31 million | $20.67 |
| All supplied sets, three seeds | 10,590 | 804.94 million | $62.00 |

The default base-model test contains 600 locked contract questions and 1,670 public items. The runner withholds one public item about weapon deployment. This leaves 2,269 eligible model requests for a direct pass. The table shows the planned record counts and cost estimates. The default test excludes the 200 locked questions at 512k. The team reports the 512k base-model result in its own table. The everyday contracts are an additional test on existing documents. The plan uses one development seed and three test seeds. With those seed counts, all supplied sets cost an estimated $58.49 if you include the locked 512k questions for all three test seeds.

An uncached direct pass over all supplied inputs costs about $20.12 before output. This exceeds the stated $14 credit balance. The provider price limits in the example apply to unit prices. They do not set a total budget for a series of calls.

## What changes with the reading method?

- **Fixed chunks.** Split the package into 8,192-token pieces. Ask the model for notes on each piece. Send the notes in one final request per question. Using target package lengths gives an estimate of 17,800 calls for the locked core, or 34,305 for all core splits. The runner counts chunks after it adds document headings.
- **Recursive language model (RLM).** The root model controls the task. It can search the package, read an excerpt, or send the excerpt to a reader model. Count each root call and each reader call. The agent selects these actions, so the dataset does not determine the call count or price.
- **Implementation.** The runner supports direct reading, fixed chunks and the RLM agent. It records model requests and their charges. Use the report command to score saved answers locally. [Run and score the evaluation](RUNNER.md)

A fixed-chunk pass over all supplied sets would cost about $23.99 under one example budget. This assumes 256 billed output tokens per chunk and 512 per final answer. Each chunk contributes 128 visible note tokens and 10 format tokens to the final request. Each call adds 200 instruction tokens. This example uses direct reading for the public and everyday sets.

The full comparison in the evaluation plan also requires the tuned models and local measurements. Its total cost depends on the agent traces, serving setup and judge models.
