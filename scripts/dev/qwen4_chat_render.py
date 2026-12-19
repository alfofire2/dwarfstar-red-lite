#!/usr/bin/env python3
"""dev86, development only: what a GGUF's tokenizer.chat_template renders for one user turn with thinking off.

    qwen4_chat_render.py MODEL.gguf USERS.txt

USERS.txt holds one user message per line with the \\n \\t \\r \\\\ escapes of the tokenizer corpus; the output is one
line per message with the same escapes: the template rendered by jinja2 for messages=[{role: user, content: line}],
add_generation_prompt=true, enable_thinking=false. scripts/dev/qwen4_tokenizer_check.sh tokenizes it with llama.cpp and
compares with `redlite-qwen4 tokenize --chat`, whose prefix is a fixed string (rl_tokenizer_qwen4_chat_prompt).
"""
import struct
import sys

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


def chat_template(path):
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:
        def string():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n)

        def value(kind):
            if kind == 8:
                return string()
            if kind == 9:
                item, n = struct.unpack("<IQ", f.read(12))
                if item in scalar:
                    f.seek(n * struct.calcsize(scalar[item]), 1)
                else:
                    for _ in range(n):
                        value(item)
                return None
            return f.read(struct.calcsize(scalar[kind]))

        magic, _version, _tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            sys.exit(f"{path} is not a GGUF file")
        for _ in range(n_kv):
            key = string()
            (kind,) = struct.unpack("<I", f.read(4))
            v = value(kind)
            if key == b"tokenizer.chat_template":
                return v.decode("utf-8")
    sys.exit(f"{path} has no tokenizer.chat_template")


class Generation(Extension):
    """{% generation %} ... {% endgeneration %} of Hugging Face templates: marks the assistant mask, renders its body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        return nodes.Scope(parser.parse_statements(["name:endgeneration"], drop_needle=True), lineno=lineno)


def raise_exception(message):
    raise ValueError(message)


def unescape(line):
    out, i = [], 0
    while i < len(line):
        pair = line[i:i + 2]
        if pair in ("\\n", "\\t", "\\r", "\\\\"):
            out.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\"}[pair[1]])
            i += 2
        else:
            out.append(line[i])
            i += 1
    return "".join(out)


def main():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[Generation])
    env.globals["raise_exception"] = raise_exception
    template = env.from_string(chat_template(sys.argv[1]))
    with open(sys.argv[2], encoding="utf-8", newline="\n") as f:
        for line in f.read().split("\n")[:-1]:
            text = template.render(messages=[{"role": "user", "content": unescape(line.removesuffix("\r"))}],
                                   add_generation_prompt=True, enable_thinking=False)
            sys.stdout.write(text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r") + "\n")


if __name__ == "__main__":
    main()
