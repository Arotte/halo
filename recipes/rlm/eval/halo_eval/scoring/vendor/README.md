# External score implementations

The runner scores saved responses locally. IFEval uses four Python packages and the English sentence tokenizer. Install them once in the Python environment that runs the report.

```sh
python -m pip install -r scorer-requirements.txt
python -m nltk.downloader punkt_tab
```

The following upstream files supply the checks.

| Test | Source | Local changes |
| --- | --- | --- |
| IFEval | [Google Research, revision e6890f8](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) | The four evaluator modules retain the upstream code. The caller fixes the language detector seed at zero. The Apache 2.0 license applies. |
| BFCL | [Gorilla, revision 58f57e9](https://github.com/ShishirPatil/gorilla/blob/58f57e9124ea981403792dd51e00a6577e621fae/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py) | The local copy includes the Python checks for the four frozen categories. It omits the Java, JavaScript and model registry dependencies. The adapter restores the original function names before scoring. The Apache 2.0 license applies. |
| OOLONG | [OOLONG, revision 0bb7eab](https://github.com/abertsch72/oolong/blob/0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c/src/eval/eval_helpers.py) | The local copy contains the two synthetic scoring functions. The import for dates is local to the date branch. The frozen test has numeric, label and comparison answers. The MIT license applies. |

The other seven tests use the rules in the external data manifest. The report gives mean precision, recall and F1 across the 20 pair-finding prompts. CUAD uses a maximum one-to-one matching between expected spans and quoted passages. A passage can match a span if their character overlap divided by their union is at least 0.5. Each reference span and each predicted passage can match once. The report pools the match counts across contracts and gives recall for each clause type.
