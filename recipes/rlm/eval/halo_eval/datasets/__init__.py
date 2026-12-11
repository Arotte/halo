"""Load evaluation items: the contract packages (core) and the ten public suites (external).

An item is one question with its public input: system, context, question and limits.
Gold answers stay in data/ and are read only by the scorers.
"""

import gzip
import hashlib
import json

from ..paths import contracts_dir
from .external import external_items


def load_items(root, section, split="test", full=False, limits=None, conform=False):
    if section in ("core", "all"):
        folder = contracts_dir(root, split)
        for line in (folder / "catalog.jsonl").read_text().splitlines():
            row = json.loads(line)
            if not full and row["target_tokens"] > 131072:
                continue
            raw = gzip.decompress((folder / row["path"]).read_bytes())
            if hashlib.sha256(raw).hexdigest() != row["sha256_json"]:
                raise ValueError("Input hash mismatch.")
            pkg = json.loads(raw)
            context = "\n\n".join(
                f"[Document {d['document_id']}]\n{d['text']}" for d in pkg["documents"]
            )
            for q in pkg["questions"]:
                fields = json.dumps(
                    q["response_schema"], ensure_ascii=False, separators=(",", ":")
                )
                question = q["question"] + "\nRequired response fields: " + fields
                if q.get("playbook"):
                    question += "\nRisk rules: " + json.dumps(
                        q["playbook"], ensure_ascii=False
                    )
                yield {
                    "id": pkg["id"] + "/" + q["task"],
                    "package": pkg["id"],
                    "task": q["task"],
                    "suite": "core",
                    "bin": row["target_tokens"],
                    "context": context,
                    "question": question,
                    "system": "Use the contract documents as evidence. Give only the requested JSON. Copy supporting words exactly.",
                    "max_tokens": 1024 if q["task"] in ("R1", "C1", "C6") else 2048,
                    **({"schema": q["response_schema"]} if conform else {}),
                    **(limits or {}),
                }
    if section in ("external", "all"):
        yield from external_items(root)
