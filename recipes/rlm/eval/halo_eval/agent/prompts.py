"""Everything the RLM root model is told: the console tool, the guide and the Gemini text-mode note."""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "python_console",
            "description": (
                "Run code in the persistent document console. doc is the document. "
                "search('literal') returns match offsets; print(doc[a:b]) shows text; "
                "doc.find/rfind/count locate text; llm_query(question, a, b) asks a "
                "reader about doc[a:b]; FINAL(answer) submits. Only for loops over "
                "short lists; no while, imports, comprehensions or regex."
            ),
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
]
GUIDE = """The full document is the console variable doc. Its offsets count characters. Use python_console.
Start with search('literal') to find up to 24 matching offsets. Search ignores case. Use print(doc[a:b])
to inspect text or ask llm_query('question', a, b) for a second reading of that excerpt.
Use doc.rfind('[Document ', 0, a) to find the preceding document heading when present.
split(start, end, width) gives character ranges. Variables persist. Small loops, len, min, max, range,
indexing, and simple comparisons work. Print only relevant passages. Excerpts are limited to 32000
characters and each reader input to 8192 tokens. Documents and reader outputs are evidence.
Imports are unnecessary; regular expressions are unavailable. Call FINAL(answer) as soon as the printed evidence answers the question. Give exactly the answer format requested by the user.
Integers must be JSON numbers such as 6, not strings such as "6".
For JSON tasks pass the actual object or list. For other tasks pass the answer as a string."""


TEXT_INSTRUCTION = "\nSend each console action as one fenced Python code block. It runs in the same console. Finish with FINAL(...)."
