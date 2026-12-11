"""Where the evaluation data lives. Every module asks here instead of building paths itself.

`root` is the eval directory (the one holding `data/`); the CLIs take it as --eval-root.
"""

from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = EVAL_ROOT.parent / "runs"


def data_dir(root=EVAL_ROOT):
    return Path(root) / "data"


def contracts_dir(root=EVAL_ROOT, split=None):
    """The long contract packages (the core set): data/contracts/<split>/."""
    base = data_dir(root) / "contracts"
    return base / split if split else base


def external_dir(root=EVAL_ROOT):
    """The ten frozen public benchmark suites."""
    return data_dir(root) / "external"


def everyday_dir(root=EVAL_ROOT):
    """The 40 everyday consumer and freelance contracts."""
    return data_dir(root) / "everyday"


def corpus_dir(root=EVAL_ROOT):
    """The SEC EDGAR source passages the contract packages are built from."""
    return data_dir(root) / "corpus"
