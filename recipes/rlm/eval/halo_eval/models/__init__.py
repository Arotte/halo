"""Model access: the OpenRouter router, the spend/cache ledger and the Mini tokenizer.

    router.py     Router.call: one chat request, reserved, cached, retried
    ledger.py     Ledger: SQLite cache of every call and the spend limit
    errors.py     BudgetStop, ProviderError and friends
    tokenizer.py  MiniTokens: token counts and chunking with the pinned Mini tokenizer
    reconcile.py  CLI: fetch saved generation charges from OpenRouter (no model calls)
"""
