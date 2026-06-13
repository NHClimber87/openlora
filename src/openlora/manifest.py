"""Manifest read/update helpers and the chat-pair builders.

The manifest (``manifest.json`` inside ``lora_dir``) is the single source of
truth for adapter lifecycle state:

    data-ready  -> training JSONL written, not yet trained
    trained     -> PEFT safetensors saved
    gguf-ready  -> converted to .gguf and loadable into llama-server

These functions are pure / filesystem-only — no network, no torch — so they are
easy to unit test.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Chat-pair construction (shared by data-gen)
# ---------------------------------------------------------------------------


def make_pair(system: str, user: str, assistant: str) -> dict:
    """Build one chat-format training record (system/user/assistant)."""
    return {
        "messages": [
            {"role": "system", "content": system.strip()},
            {"role": "user", "content": user.strip()},
            {"role": "assistant", "content": assistant.strip()},
        ]
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    """Write a list of dict records as newline-delimited JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    print(f"  -> wrote {len(records)} records to {path}")


def read_jsonl(path: Path) -> list[dict]:
    """Read newline-delimited JSON into a list of dicts (blank lines skipped)."""
    records: list[dict] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def split_train_eval(pairs: list[dict], train_frac: float = 0.8) -> tuple[list[dict], list[dict]]:
    """Deterministic positional 80/20 split (no shuffle — caller controls order)."""
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1), got {train_frac}")
    split = int(len(pairs) * train_frac)
    return pairs[:split], pairs[split:]


# ---------------------------------------------------------------------------
# Manifest state
# ---------------------------------------------------------------------------


def load_manifest(manifest_path: Path) -> dict:
    """Load the manifest, returning an empty-but-valid shape if absent."""
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text())
        data.setdefault("adapters", {})
        return data
    return {"adapters": {}}


def save_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))


def update_adapter(manifest: dict, name: str, fields: dict) -> dict:
    """Merge ``fields`` into ``manifest['adapters'][name]`` (created if absent).

    Uses setdefault so the first write on a brand-new adapter does not KeyError.
    Returns the manifest for chaining.
    """
    manifest.setdefault("adapters", {})
    manifest["adapters"].setdefault(name, {}).update(fields)
    return manifest


def now_iso() -> str:
    return datetime.datetime.now().isoformat()
