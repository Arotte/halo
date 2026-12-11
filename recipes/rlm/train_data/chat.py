"""Export general chat rows to mix into SFT (keeps general skills).

    python -m train_data.chat --out train_data/out/chat.jsonl --n 2000

Reads HuggingFaceH4/ultrachat_200k (split train_sft), the dataset of Halo's own Mini SFT
recipe, and writes a fixed random sample as {"messages": [...]} lines. Needs the `datasets`
package and access to huggingface.co. pick.py takes the file with --chat.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--max-chars", type=int, default=12000, help="Skip long chats; rows must fit 8k tokens.")
    args = ap.parse_args()
    from datasets import load_dataset

    data = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(args.out, "w", encoding="utf-8") as fh:
        for row in data:
            messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
            if sum(len(m["content"]) for m in messages) > args.max_chars:
                continue
            fh.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
            kept += 1
            if kept == args.n:
                break
    print("wrote", kept, "chat rows to", args.out)


if __name__ == "__main__":
    main()
