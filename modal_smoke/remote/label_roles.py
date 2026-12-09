"""Count labelled (trained) tokens by chat role in dumped batches: python label_roles.py TOKENIZER_DIR DUMP_DIR OUT.json"""
import glob
import json
import sys

import torch
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
markers = {"<|message_user|>": "user", "<|message_model|>": "assistant", "<|message_system|>": "system",
           "<|message_tool|>": "tool"}
ids = {tok.convert_tokens_to_ids(m): r for m, r in markers.items()}
result = {"marker_ids": {r: i for i, r in ids.items()}, "batches": []}
for path in sorted(glob.glob(sys.argv[2] + "/batch*.pt")):
    b = torch.load(path)
    inp, lab = b["input_ids"], b["labels"]
    counts, totals = {}, {}
    # labels may be shifted or not; count a label at position j as belonging to the token at j
    for row in range(inp.shape[0]):
        role = "none"
        for j, t in enumerate(inp[row].tolist()):
            role = ids.get(t, role)
            totals[role] = totals.get(role, 0) + 1
            if lab[row, j].item() != -100:
                counts[role] = counts.get(role, 0) + 1
    labelled = lab[lab != -100]
    first = [j for j in range(lab.shape[1]) if lab[0, j] != -100][:1]
    result["batches"].append({
        "file": path, "shape": list(inp.shape), "tokens_by_role": totals, "labelled_by_role": counts,
        "labelled_total": int(labelled.numel()),
        "labels_equal_inputs_where_set": bool((lab[lab != -100] == inp[lab != -100]).all()),
        "sample_labelled_text": tok.decode(inp[0, first[0]:first[0] + 120]) if first else "",
    })
json.dump(result, open(sys.argv[3], "w"), indent=1)
print(json.dumps(result, indent=1))
