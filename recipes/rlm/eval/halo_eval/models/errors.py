"""Provider errors and the error texts the ledger recognises in saved calls."""

TLS_CONNECT_TIMEOUT = "curl: (28) SSL connection timeout"
LEGACY_TLS_CONNECT_TIMEOUT = "Unconfirmed request, curl code 28: " + TLS_CONNECT_TIMEOUT

EMPTY_RESPONSE_502 = "OpenRouter 502: Provider returned an empty response."
LEGACY_EMPTY_RESPONSE_502 = (
    "Unconfirmed provider result HTTP 502: {'message': 'Provider returned an empty response', "
    "'code': 502, 'metadata': {'provider_name': 'Google AI Studio'}}"
)
MISSING_USAGE = "Incomplete usage or response data: 'usage'"


class BudgetStop(RuntimeError):
    pass


class ProviderError(RuntimeError):
    pass


class GenerationNotFound(ProviderError):
    pass


class PendingReceipt(ProviderError):
    def __init__(self, key, raw):
        super().__init__("Generation usage needs reconciliation.")
        self.key, self.raw = key, raw



class Rejected(ProviderError):
    pass
