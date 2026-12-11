"""The restricted Python console (sandbox) the RLM root model acts through.

The root sends Python-like code; Console interprets a safe subset of it with
`ast`, never `exec`. It exposes the document as `doc`, literal search, slices,
`llm_query` (a reader call on an excerpt) and `FINAL(answer)`.
"""

import ast
import json
import re

from ..chat import chat_tokens, messages, reply_text
from ..limits import READER_TOKENS, reader_input_limit
from .conform import conform

MAX_READERS = 6
MAX_BLOCK = 32000
MAX_DISPLAY = 4800
NOOP_IMPORTS = {"re", "json", "math"}
# Text methods on a string or a doc slice, with their argument counts.
TEXT_METHODS = {
    "replace": 2,
    "lower": 0,
    "upper": 0,
    "strip": 0,
    "startswith": 1,
    "endswith": 1,
}

KEYWORD_ORDER = {
    "FINAL": ("answer",),
    "llm_query": ("question", "start", "end"),
}


class InvalidAction(ValueError):
    """The model can correct this action on a subsequent turn."""


class View:
    """A document span. The console never gives Python code access to its attributes."""

    __slots__ = ("a", "b")

    def __init__(self, a, b):
        self.a, self.b = a, b


class Console:
    def __init__(self, item, ask, tok):
        self.text = item["context"]
        self.ask, self.tok = ask, tok
        self.env = {
            "doc": View(0, len(self.text)),
            "null": None,
            "true": True,
            "false": False,
        }
        self.readers = 0
        self.final = None
        self.observed = []
        self.events = []
        self.out = ""
        self.ops = 0
        self.search_budget = 48 * len(self.text)
        self.reader_tokens = item.get("reader_tokens", READER_TOKENS)
        self.schema = item.get("schema")
        self.reader_input = reader_input_limit(item)

    def scalar(self, v):
        if isinstance(v, View):
            if v.b - v.a > MAX_BLOCK:
                raise InvalidAction("Select a shorter document excerpt.")
            return self.text[v.a : v.b]
        return v

    def bounded(self, v):
        if isinstance(v, int) and abs(v) > 10**12:
            raise InvalidAction("Integer is too large.")
        if isinstance(v, (str, list, tuple, dict)):
            if len(v) > (MAX_BLOCK if isinstance(v, str) else 256):
                raise InvalidAction("Value is too large.")
            if isinstance(v, (list, tuple, dict)):
                nodes = 0

                def check(value, depth):
                    nonlocal nodes
                    nodes += 1
                    if depth > 8 or nodes > 1024:
                        raise InvalidAction("Container is too large.")
                    if isinstance(value, (list, tuple, dict)):
                        for child in (
                            value.values() if isinstance(value, dict) else value
                        ):
                            check(child, depth + 1)

                check(v, 0)
        return v

    def json_text(self, value, limit, truncate=False):
        pieces = []
        remaining = limit

        def span_text(obj):
            if isinstance(obj, View):
                return self.scalar(obj)
            raise TypeError("Unsupported JSON value.")

        try:
            for piece in json.JSONEncoder(
                ensure_ascii=False, allow_nan=False, default=span_text
            ).iterencode(value):
                if len(piece) > remaining:
                    if not truncate:
                        raise InvalidAction("The submitted answer is too long.")
                    pieces.append(piece[:remaining])
                    break
                pieces.append(piece)
                remaining -= len(piece)
        except (ValueError, TypeError) as e:
            raise InvalidAction(
                "Use JSON values. Print document spans individually."
            ) from e
        return "".join(pieces)

    def display(self, v):
        room = MAX_DISPLAY - len(self.out)
        if room <= 0 or v is None:
            return
        if isinstance(v, View):
            shown = min(v.b - v.a, room)
            self.observed.append([v.a, v.a + shown])
            self.out += self.text[v.a : v.a + shown]
        elif isinstance(v, (list, tuple)) and any(isinstance(x, View) for x in v):
            for x in v:
                self.display(x)
        elif isinstance(v, (list, dict, tuple)):
            self.out += self.json_text(v, room, truncate=True)
        else:
            self.out += str(v)[:room]
        if len(self.out) < MAX_DISPLAY:
            self.out += "\n"

    def integer(self, x):
        if type(x) is not int:
            raise InvalidAction("A character offset must be an integer.")
        return x

    def interval(self, a, b):
        a, b, _ = slice(self.integer(a), self.integer(b)).indices(len(self.text))
        return View(a, max(a, b))

    def allow_search(self, needle, width):
        if len(needle) > 256:
            raise InvalidAction("Use a search term of at most 256 characters.")
        if width > self.search_budget:
            raise InvalidAction(
                "Search limit reached. Use a known range or submit FINAL."
            )
        self.search_budget -= width

    def invoke(self, name, args):
        if name in {"search", "find_all"} and len(args) in (1, 2):
            needle = args[0]
            if not isinstance(needle, str) or not needle:
                raise InvalidAction("Pass a nonempty search string.")
            start = self.integer(args[1]) if len(args) == 2 else 0
            self.allow_search(needle, max(0, len(self.text) - max(0, start)))
            matches = []
            for match in re.compile(re.escape(needle), re.I).finditer(
                self.text, max(0, start)
            ):
                matches.append(match.start())
                if len(matches) >= 24:
                    break
            self.events.append({"action": "search", "term": needle, "offsets": matches})
            return matches
        if name in {"peek", "read"} and len(args) == 2:
            return self.interval(*args)
        if name == "split" and len(args) == 3:
            a, b, w = (self.integer(x) for x in args)
            if not (
                0 <= a <= b <= len(self.text) and w > 0 and (b - a + w - 1) // w <= 256
            ):
                raise InvalidAction("Use valid offsets and at most 256 ranges.")
            return [(i, min(i + w, b)) for i in range(a, b, w)]
        if name == "llm_query" and len(args) in (2, 3):
            if self.readers >= MAX_READERS:
                raise InvalidAction(
                    "Reader limit reached. Inspect a passage or submit FINAL."
                )
            passage = self.interval(*args[1:]) if len(args) == 3 else args[1]
            if not isinstance(passage, View) or not isinstance(args[0], str):
                raise InvalidAction(
                    "Use llm_query(question, start, end) or pass a doc slice."
                )
            inp = messages(
                "Read this excerpt. Preserve relevant identifiers and exact quotes. If evidence is absent, say so.",
                args[0] + "\n\n" + self.scalar(passage),
            )
            if chat_tokens(self.tok, inp) > self.reader_input:
                raise InvalidAction(
                    f"Reader input exceeds {self.reader_input} tokens. Use a smaller span."
                )
            self.readers += 1
            result = self.ask(
                inp,
                role="rlm_reader",
                max_tokens=self.reader_tokens,
            )
            reply = reply_text(result)
            self.events.append(
                {
                    "action": "reader",
                    "range": [passage.a, passage.b],
                    "question": args[0],
                    "reply": reply,
                }
            )
            if result.get("_response_status") == "provider_content_block":
                self.events[-1].update(
                    status="provider_content_block",
                    native_finish_reason=result.get("_native_finish_reason"),
                )
            self.observed.append([passage.a, passage.b])
            return reply[:MAX_DISPLAY]
        if name == "FINAL" and len(args) == 1:
            val = self.scalar(args[0])
            if self.schema is not None and isinstance(val, str):
                try:
                    parsed = json.loads(val)
                except ValueError:
                    parsed = None
                if isinstance(parsed, (list, dict)):
                    val = parsed
            if self.schema is not None and isinstance(val, (list, dict)):
                val = conform(val, self.schema, self.events)
            if isinstance(val, str):
                self.final = val
            elif isinstance(val, (list, dict, int, float, bool)):
                self.final = self.json_text(val, MAX_BLOCK)
            else:
                raise InvalidAction("Submit JSON data or a string.")
            return None
        if name == "print":
            for x in args:
                self.display(x)
            return None
        if name == "len" and len(args) == 1:
            v = args[0]
            if isinstance(v, View):
                return v.b - v.a
            if isinstance(v, (str, list, tuple, dict)):
                return len(v)
        if name == "range" and 1 <= len(args) <= 3:
            args = [self.integer(x) for x in args]
            if len(args) == 3 and not args[2]:
                raise InvalidAction("Zero range step.")
            out = range(*args)
            if len(out) > 64:
                raise InvalidAction("Use at most 64 iterations.")
            return list(out)
        if name in ("min", "max") and args:
            vals = (
                args[0]
                if len(args) == 1 and isinstance(args[0], (list, tuple))
                else args
            )
            if not vals:
                raise InvalidAction("Empty list.")
            return (min if name == "min" else max)(self.integer(x) for x in vals)
        raise InvalidAction("Unknown operation or invalid arguments: " + name)

    def expr(self, n):
        self.tick()
        if isinstance(n, ast.Constant) and isinstance(
            n.value, (str, int, float, bool, type(None))
        ):
            return self.bounded(n.value)
        if isinstance(n, ast.Name):
            if n.id not in self.env:
                raise InvalidAction("Unknown variable: " + n.id)
            return self.env[n.id]
        if isinstance(n, (ast.List, ast.Tuple)):
            return self.bounded([self.expr(x) for x in n.elts])
        if isinstance(n, ast.Dict):
            keys = [self.expr(k) for k in n.keys]
            if any(not isinstance(k, str) for k in keys):
                raise InvalidAction("Use string keys.")
            return self.bounded(dict(zip(keys, [self.expr(v) for v in n.values])))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -self.integer(self.expr(n.operand))
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub)):
            a, b = self.expr(n.left), self.expr(n.right)
            if isinstance(n.op, ast.Add) and isinstance(a, str) and isinstance(b, str):
                return self.bounded(a + b)
            if (
                isinstance(n.op, ast.Add)
                and isinstance(a, (list, tuple))
                and isinstance(b, (list, tuple))
            ):
                return self.bounded(list(a) + list(b))
            a, b = self.integer(a), self.integer(b)
            return self.bounded(a + b if isinstance(n.op, ast.Add) else a - b)
        if isinstance(n, ast.Compare) and len(n.ops) == 1:
            a, b = self.expr(n.left), self.expr(n.comparators[0])
            if isinstance(n.ops[0], ast.Eq):
                return a == b
            if isinstance(n.ops[0], ast.NotEq):
                return a != b
            a, b = self.integer(a), self.integer(b)
            if isinstance(n.ops[0], ast.Lt):
                return a < b
            if isinstance(n.ops[0], ast.Gt):
                return a > b
            if isinstance(n.ops[0], ast.LtE):
                return a <= b
            if isinstance(n.ops[0], ast.GtE):
                return a >= b
        if isinstance(n, ast.Subscript):
            v = self.expr(n.value)
            index = n.slice
            if isinstance(index, ast.Slice):
                if index.step:
                    raise InvalidAction("Use a start:end slice.")
                a = self.integer(self.expr(index.lower)) if index.lower else None
                b = self.integer(self.expr(index.upper)) if index.upper else None
                if isinstance(v, View):
                    i, j, _ = slice(a, b).indices(v.b - v.a)
                    return View(v.a + i, v.a + max(i, j))
                if isinstance(v, (str, list, tuple)):
                    return v[a:b]
            else:
                k = self.expr(index)
                try:
                    if isinstance(v, View):
                        i = self.integer(k)
                        if i < 0:
                            i += v.b - v.a
                        if not 0 <= i < v.b - v.a:
                            raise InvalidAction("Offset beyond excerpt.")
                        return View(v.a + i, v.a + i + 1)
                    if isinstance(v, (str, dict, list, tuple)):
                        return v[k]
                except (TypeError, KeyError, IndexError) as e:
                    raise InvalidAction("Invalid index.") from e
        if isinstance(n, ast.Call) and n.keywords:
            name = n.func.id if isinstance(n.func, ast.Name) else None
            order = KEYWORD_ORDER.get(name)
            if not order or any(k.arg is None for k in n.keywords):
                raise InvalidAction(
                    "Keyword arguments work only in FINAL(answer=...) and "
                    "llm_query(question=..., start=..., end=...)."
                )
            given = {k.arg: k for k in n.keywords}
            if len(given) != len(n.keywords) or not set(given) <= set(order):
                raise InvalidAction(
                    "Use keywords " + ", ".join(order) + " for " + name + "."
                )
            values = [self.expr(a) for a in n.args]
            for key in order[len(values) :]:
                if key in given:
                    values.append(self.expr(given.pop(key).value))
                else:
                    break
            if given:
                raise InvalidAction("Pass " + name + " arguments in order.")
            return self.invoke(name, values)
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in TEXT_METHODS
        ):
            v = self.scalar(self.expr(n.func.value))
            args = [self.scalar(self.expr(a)) for a in n.args]
            if not isinstance(v, str) or not all(isinstance(a, str) for a in args):
                raise InvalidAction(
                    n.func.attr + " works on text and string arguments."
                )
            if len(args) != TEXT_METHODS[n.func.attr]:
                raise InvalidAction("Invalid arguments for " + n.func.attr + ".")
            return self.bounded(getattr(v, n.func.attr)(*args))
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "append"
        ):
            raise InvalidAction("Lists are values here. Use items = items + [x].")
        if isinstance(n, ast.Call):
            args = [self.expr(a) for a in n.args]
            if isinstance(n.func, ast.Name):
                return self.invoke(n.func.id, args)
            if isinstance(n.func, ast.Attribute) and n.func.attr in {
                "find",
                "rfind",
                "count",
            }:
                v = self.expr(n.func.value)
                if (
                    isinstance(v, View)
                    and 1 <= len(args) <= 3
                    and isinstance(args[0], str)
                ):
                    size = v.b - v.a
                    a, b, _ = slice(
                        self.integer(args[1]) if len(args) > 1 else None,
                        self.integer(args[2]) if len(args) > 2 else None,
                    ).indices(size)
                    self.allow_search(args[0], max(0, b - a))
                    found = getattr(self.text, n.func.attr)(args[0], v.a + a, v.a + b)
                    return found if n.func.attr == "count" or found < 0 else found - v.a
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id in NOOP_IMPORTS
        ):
            raise InvalidAction(
                n.func.value.id
                + "."
                + n.func.attr
                + " is unavailable. Use search('literal') for offsets and print(doc[a:b])."
            )
        raise InvalidAction(
            "Unsupported Python ("
            + type(n).__name__
            + "). Use search, doc slices, llm_query, print, len, range, min, max and FINAL."
        )

    def tick(self):
        self.ops += 1
        if self.ops > 1200:
            raise InvalidAction("Too many operations in one turn.")

    def assign(self, target, v):
        if (
            isinstance(target, (ast.List, ast.Tuple))
            and isinstance(v, (list, tuple))
            and len(target.elts) == len(v)
        ):
            for t, x in zip(target.elts, v):
                self.assign(t, x)
        elif isinstance(target, ast.Name) and target.id == "FINAL":
            self.invoke("FINAL", [v])
        elif (
            isinstance(target, ast.Name)
            and not target.id.startswith("_")
            and target.id != "doc"
        ):
            if target.id not in self.env and len(self.env) >= 128:
                raise InvalidAction("Too many variables.")
            self.env[target.id] = v
        else:
            raise InvalidAction("This assignment is unavailable.")

    def statements(self, body):
        for s in body:
            self.tick()
            if isinstance(s, ast.Expr):
                self.display(self.expr(s.value))
            elif isinstance(s, ast.Assign) and len(s.targets) == 1:
                self.assign(s.targets[0], self.expr(s.value))
            elif isinstance(s, ast.If):
                self.statements(s.body if self.expr(s.test) else s.orelse)
            elif isinstance(s, (ast.Import, ast.ImportFrom)):
                names = (
                    [a.name for a in s.names]
                    if isinstance(s, ast.Import)
                    else [s.module or ""]
                )
                if not all(x in NOOP_IMPORTS for x in names):
                    raise InvalidAction(
                        "Imports are unavailable. The console already provides its operations."
                    )
            elif isinstance(s, ast.For) and not s.orelse:
                seq = self.expr(s.iter)
                if not isinstance(seq, (list, tuple)) or len(seq) > 64:
                    raise InvalidAction("Loop needs a short list.")
                for x in seq:
                    self.assign(s.target, x)
                    self.statements(s.body)
                    if self.final is not None:
                        break
            else:
                if isinstance(s, ast.While):
                    raise InvalidAction(
                        "while is unavailable. Use for i in range(n) with n at most 64."
                    )
                raise InvalidAction(
                    "Unsupported statement ("
                    + type(s).__name__
                    + "). Use expressions, assignments, a short for loop, or an if statement."
                )
            if self.final is not None:
                break

    def execute(self, code):
        self.ops = 0
        self.out = ""
        if not isinstance(code, str) or not code.strip() or len(code) > 12000:
            raise InvalidAction("Invalid code length.")
        try:
            tree = ast.parse(code)
        except (ValueError, RecursionError, SyntaxError) as e:
            raise InvalidAction("Invalid Python syntax.") from e
        if sum(1 for _ in ast.walk(tree)) > 512:
            raise InvalidAction("Use a smaller code block.")
        self.statements(tree.body)
        return self.out
