"""Stage 1 — corpus -> JSONL.

Scrapes a folder of markdown / source files into chat-format training pairs.
The extraction primitives (``extract_sections``, ``extract_code_blocks``,
``make_pair``, the 80/20 split, the manifest write) are fully generic — point
``--source`` at any docs/code folder and you get a JSONL corpus you can QLoRA on.

A single built-in example adapter, ``code-docstrings``, demonstrates the pattern
end to end against ``examples/sample_docs/`` without any proprietary content.
To add your own adapter, write a function that returns ``list[dict]`` of
``make_pair(...)`` records and register it in ``ADAPTERS`` below.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from .config import Config
from .manifest import (
    load_manifest,
    make_pair,
    now_iso,
    save_manifest,
    split_train_eval,
    update_adapter,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Generic extraction helpers
# ---------------------------------------------------------------------------


def read_text(path: Path) -> str:
    if path.exists():
        return path.read_text(errors="replace")
    return ""


def extract_sections(text: str, header_prefix: str = "##") -> dict[str, str]:
    """Split markdown into {header_title: body} by a given header level."""
    sections: dict[str, str] = {}
    current_title: str | None = None
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith(header_prefix + " "):
            if current_title:
                sections[current_title] = "\n".join(current_lines).strip()
            current_title = line.lstrip("#").strip()
            current_lines = []
        elif current_title:
            current_lines.append(line)
    if current_title:
        sections[current_title] = "\n".join(current_lines).strip()
    return sections


def extract_code_blocks(text: str) -> list[tuple[str, str]]:
    """Return (language, body) tuples for every fenced code block in markdown."""
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)\n```", text, re.DOTALL)
    return [(lang or "text", body) for lang, body in blocks]


def extract_python_docstrings(text: str) -> list[tuple[str, str]]:
    """Pull (def/class signature, docstring) pairs out of Python source.

    Pure-string parsing (no import of the target module), so it is safe to run
    over untrusted source. Returns pairs whose docstring is non-trivial.
    """
    pairs: list[tuple[str, str]] = []
    pattern = re.compile(
        r"^(?P<sig>(?:def|class)\s+[^\n]*?:)\s*\n\s*(?P<quote>\"\"\"|''')(?P<doc>.*?)(?P=quote)",
        re.DOTALL | re.MULTILINE,
    )
    for m in pattern.finditer(text):
        sig = " ".join(m.group("sig").split())
        doc = m.group("doc").strip()
        if doc and len(doc) >= 12:
            pairs.append((sig, doc))
    return pairs


# ---------------------------------------------------------------------------
# Example adapter: code-docstrings
# ---------------------------------------------------------------------------

DOCSTRING_SYSTEM = (
    "You are a precise software documentation assistant. Given a function or "
    "class signature, write a clear, accurate docstring describing what it does, "
    "its parameters, and its return value. Be concise. Do not invent behavior "
    "that the signature does not imply."
)

MARKDOWN_SYSTEM = (
    "You are a technical writer. Given a documentation topic, explain it clearly "
    "and accurately using the project's own conventions."
)


def gen_code_docstrings(corpus_dir: Path) -> list[dict]:
    """Build training pairs from a corpus folder.

    Two generic sources:
      * Python files  -> (signature -> docstring) pairs
      * Markdown files -> (section title -> section body) pairs
    """
    pairs: list[dict] = []

    for py in sorted(corpus_dir.rglob("*.py")):
        text = read_text(py)
        for sig, doc in extract_python_docstrings(text):
            pairs.append(
                make_pair(
                    DOCSTRING_SYSTEM,
                    f"Write a docstring for this signature:\n\n{sig}",
                    doc,
                )
            )

    for md in sorted(corpus_dir.rglob("*.md")):
        text = read_text(md)
        for title, body in extract_sections(text, "##").items():
            if len(body) < 80:
                continue
            pairs.append(
                make_pair(
                    MARKDOWN_SYSTEM,
                    f"Explain the documentation section: {title}",
                    body[:2000],
                )
            )

    print(f"  code-docstrings: {len(pairs)} pairs generated from {corpus_dir}")
    return pairs


# Register adapter name -> generator. Add your own here.
ADAPTERS = {
    "code-docstrings": gen_code_docstrings,
}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def generate(adapter: str, cfg: Config, train_frac: float = 0.8) -> int:
    """Generate JSONL for one adapter, write the splits, update the manifest.

    Returns the number of training records written.
    """
    if adapter not in ADAPTERS:
        raise KeyError(f"unknown adapter '{adapter}'. Known: {', '.join(ADAPTERS)}")

    print(f"\n=== Generating: {adapter} ===")
    pairs = ADAPTERS[adapter](cfg.corpus_dir)
    if not pairs:
        print(f"  WARNING: no pairs generated for {adapter} (is {cfg.corpus_dir} populated?)")
        return 0

    train, eval_ = split_train_eval(pairs, train_frac)
    out_dir = cfg.training_data_dir / adapter
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "eval.jsonl", eval_)

    manifest = load_manifest(cfg.manifest_path)
    update_adapter(
        manifest,
        adapter,
        {
            "status": "data-ready",
            "training_data": str(out_dir / "train.jsonl"),
            "record_count": len(train),
            "data_generated": now_iso(),
            "base_model": cfg.base_model,
        },
    )
    save_manifest(cfg.manifest_path, manifest)
    print(f"  manifest updated: {adapter} -> data-ready ({len(train)} records)")
    return len(train)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenLoRA Stage 1 — corpus to JSONL")
    parser.add_argument(
        "--adapter",
        default="all",
        help=f"adapter to generate (known: {', '.join(ADAPTERS)}, or 'all')",
    )
    parser.add_argument("--config", help="path to openlora.yaml")
    parser.add_argument("--source", help="override corpus directory to scrape")
    parser.add_argument("--out", help="override training-data output directory")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    if args.source:
        cfg.corpus_dir = Path(args.source).expanduser()
    if args.out:
        cfg.training_data_dir = Path(args.out).expanduser()

    adapters = list(ADAPTERS) if args.adapter == "all" else [args.adapter]
    for adapter in adapters:
        generate(adapter, cfg)

    print("\nData generation complete.")
    print(f"Training data in: {cfg.training_data_dir}/")


if __name__ == "__main__":
    main()
