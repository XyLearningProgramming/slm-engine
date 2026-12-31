"""Prompts: prefixes cut to exact token counts from a text corpus, plus a unique suffix per request.

`build` cuts the corpus with a running llama.cpp server's own tokenizer, which is the model's tokenizer, so a prefix
of L tokens is exactly L tokens. The result is saved to prefixes.json and reused by every later run and site.
Prefixes of different lengths and the capacity prefixes come from disjoint parts of the corpus, so none is a prefix
of another and no hit can leak from one to the next.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent.parent / "prompts"
OUT = HERE / "prefixes.json"
CORPUS = HERE / "corpus.txt"
LENGTHS = (256, 1024, 2048)
CAPACITY_LEN = 1024
CAPACITY_MAX_K = 8
GAP = 32  # tokens left between prefixes


def prose(text: str) -> str:
    """Keeps the prose of a markdown file: code, tables, links and markup go."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"^\|.*$", " ", text, flags=re.M)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[#>*`_|]+", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def suffix(tag: str) -> str:
    return f" Question {tag}: In one sentence, what is the main point of the passage above?"


def load() -> dict:
    return json.loads(OUT.read_text())


def build(base_url: str) -> dict:
    text = CORPUS.read_text()
    with httpx.Client(timeout=600) as client:
        def tokenize(s: str) -> list[int]:
            r = client.post(f"{base_url}/tokenize", json={"content": s, "add_special": False})
            r.raise_for_status()
            return r.json()["tokens"]

        def detokenize(toks: list[int]) -> str:
            r = client.post(f"{base_url}/detokenize", json={"tokens": toks})
            r.raise_for_status()
            return r.json()["content"]

        corpus = tokenize(text)
        need = sum(LENGTHS) + len(LENGTHS) * GAP + CAPACITY_MAX_K * (CAPACITY_LEN + GAP)
        if len(corpus) < need:
            raise SystemExit(f"corpus has {len(corpus)} tokens, the prompts need {need}")
        pos = 0

        def cut(n: int) -> str:
            nonlocal pos
            s = detokenize(corpus[pos : pos + n])
            pos += n + GAP
            if len(tokenize(s)) != n:
                raise SystemExit(f"a cut text re-tokenizes to {len(tokenize(s))} tokens, not {n}")
            return s

        prompts = {
            "lengths": {str(L): cut(L) for L in LENGTHS},
            "capacity": [cut(CAPACITY_LEN) for _ in range(CAPACITY_MAX_K)],
        }
    OUT.write_text(json.dumps(prompts, indent=1) + "\n")
    return prompts
