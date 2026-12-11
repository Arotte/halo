"""Run a Halo training script, saving the first micro-batches the trainer sees (input_ids, labels) to DUMP_DIR.

    DUMP_DIR=/out python dump_run.py /workspace/scripts/training/sft.py cfg.yaml
"""
import os
import runpy
import sys

import torch

from halo.trainers import distributed_trainer as dt

DUMP_DIR = os.environ["DUMP_DIR"]
DUMP_N = int(os.environ.get("DUMP_N", "2"))
_orig = dt.DistributedTrainerMixin.training_step
_seen = {"n": 0}


def training_step(self, model, inputs, *args, **kwargs):
    if _seen["n"] < DUMP_N:
        os.makedirs(DUMP_DIR, exist_ok=True)
        keep = {k: v.detach().cpu() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        torch.save(keep, os.path.join(DUMP_DIR, f"batch{_seen['n']}.pt"))
        _seen["n"] += 1
    return _orig(self, model, inputs, *args, **kwargs)


dt.DistributedTrainerMixin.training_step = training_step
script = sys.argv[1]
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
