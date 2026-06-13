"""Configuration resolution for OpenLoRA.

Every path, port, and model id is configurable. Resolution order (highest wins):

    1. explicit CLI flags
    2. a YAML config file (``--config openlora.yaml``, or ``$OPENLORA_CONFIG``)
    3. environment variables (``OPENLORA_*``)
    4. built-in defaults (relative to the current working directory)

Nothing is hardcoded to a particular machine, user, or model. See
``.env.example`` and ``examples/openlora.example.yaml`` for the full knob list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(name: str, default: Path) -> Path:
    val = os.environ.get(name)
    return Path(val).expanduser() if val else default


@dataclass
class Config:
    """Resolved configuration for an OpenLoRA run.

    All directories default to a self-contained ``./openlora-workspace`` tree so
    the toolkit works out of the box without writing outside the project.
    """

    # Where scraped training corpora are read from (data-gen --source overrides).
    corpus_dir: Path = field(
        default_factory=lambda: _env_path("OPENLORA_CORPUS_DIR", Path.cwd() / "examples" / "sample_docs")
    )
    # Where generated JSONL train/eval splits are written.
    training_data_dir: Path = field(
        default_factory=lambda: _env_path(
            "OPENLORA_TRAINING_DATA", Path.cwd() / "openlora-workspace" / "training-data"
        )
    )
    # Where trained PEFT adapters AND converted .gguf adapters + manifest.json live.
    lora_dir: Path = field(
        default_factory=lambda: _env_path("OPENLORA_LORA_DIR", Path.cwd() / "openlora-workspace" / "lora")
    )
    # Default base model (HuggingFace id or local safetensors dir) for training.
    base_model: str = field(
        default_factory=lambda: os.environ.get("OPENLORA_BASE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    )
    # llama-server host/port for the adapter manager.
    server_host: str = field(default_factory=lambda: os.environ.get("OPENLORA_SERVER_HOST", "localhost"))
    server_port: int = field(default_factory=lambda: int(os.environ.get("OPENLORA_SERVER_PORT", "8080")))

    @property
    def manifest_path(self) -> Path:
        return self.lora_dir / "manifest.json"

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def load(cls, config_file: str | os.PathLike | None = None) -> "Config":
        """Build a Config from an optional YAML file layered over env + defaults.

        The YAML file path may also come from ``$OPENLORA_CONFIG``. Env vars and
        defaults fill any key the YAML omits.
        """
        cfg = cls()  # env + defaults

        path = config_file or os.environ.get("OPENLORA_CONFIG")
        if not path:
            return cfg

        p = Path(path).expanduser()
        if not p.exists():
            raise FileNotFoundError(f"config file not found: {p}")

        try:
            import yaml
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError("PyYAML is required to read a --config file: pip install pyyaml") from exc

        data = yaml.safe_load(p.read_text()) or {}
        return cls.from_dict(data, base=cfg)

    @classmethod
    def from_dict(cls, data: dict, base: "Config | None" = None) -> "Config":
        """Override a base Config with values from a plain dict (YAML-loaded)."""
        cfg = base or cls()
        path_keys = {"corpus_dir", "training_data_dir", "lora_dir"}
        for key, value in data.items():
            if value is None or not hasattr(cfg, key):
                continue
            if key in path_keys:
                value = Path(str(value)).expanduser()
            elif key == "server_port":
                value = int(value)
            setattr(cfg, key, value)
        return cfg
