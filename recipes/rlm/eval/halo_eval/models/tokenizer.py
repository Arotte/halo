"""Token counts, chat template, and lossless chunk boundaries for the pinned Mini release."""

import copy
import hashlib
import json
from pathlib import Path

from jinja2 import Environment
from jinja2.ext import Extension
from tokenizers import Tokenizer


class Generation(Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


class MiniTokens:
    def __init__(self, directory):
        path = Path(directory)
        raw = (path / "tokenizer.json").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
        ):
            raise ValueError("Mini tokenizer hash mismatch.")
        self.engine = Tokenizer.from_file(str(path / "tokenizer.json"))
        template = (path / "chat_template.jinja").read_bytes()
        blob = b"blob " + str(len(template)).encode() + b"\x00" + template
        if hashlib.sha1(blob).hexdigest() != "cae99e08917fe3d9ff21551a7c9a835981c69032":
            raise ValueError("Mini chat template hash mismatch.")
        env = Environment(extensions=[Generation], trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda value, **opts: json.dumps(
            value, ensure_ascii=False, **opts
        )
        self.template = env.from_string(template.decode())

    def count(self, text):
        return len(self.engine.encode(text, add_special_tokens=False).ids)

    def chat_count(self, messages, tools=None):
        history = copy.deepcopy(messages)
        for msg in history:
            for action in msg.get("tool_calls", []):
                fn = action["function"]
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"])
                    except ValueError:
                        fn["arguments"] = {"invalid": fn["arguments"]}
        render = self.template.render(
            messages=history,
            tools=tools,
            reasoning_effort="low",
            add_generation_prompt=True,
        )
        return self.count(render)

    def chunks(self, text, limit):
        if not text:
            return [""]
        enc = self.engine.encode(text, add_special_tokens=False)
        starts = [0] + [enc.offsets[i][0] for i in range(limit, len(enc.ids), limit)]
        parts = [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)]) if b > a]
        refined = []
        for part in parts:
            if self.count(part) <= limit:
                refined.append(part)
            else:
                # A boundary inside a Unicode code point can alter re-tokenization.
                cut = len(part) // 2
                refined.extend(self.chunks(part[:cut], limit))
                refined.extend(self.chunks(part[cut:], limit))
        if "".join(refined) != text:
            raise ValueError("Incomplete chunk coverage.")
        return refined
