"""Stage 4 — hot-load / unload adapters into a running llama-server.

A thin, dependency-free wrapper over llama.cpp's ``/lora`` HTTP API. The whole
point: swap a LoRA adapter into a live server with NO restart, NO reload of the
multi-GB base weights, NO downtime.

    openlora-manager load code-docstrings --port 8080 --scale 1.0
    openlora-manager status --port 8080
    openlora-manager unload --port 8080
    openlora-manager list

The ``/lora`` endpoint expects an adapter index list (POST a list of
``{"id": N, "scale": S}``). OpenLoRA loads adapters that were registered at
server start via ``--lora <file>`` and maps your friendly adapter name to its
GGUF file through the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

from .config import Config
from .manifest import load_manifest


def api_call(host: str, port: int, method: str, path: str, body=None, timeout: int = 30):
    """Issue one JSON request to the llama-server, returning parsed JSON or an
    ``{"error": ...}`` dict — never raises for an expected network/HTTP failure."""
    url = f"http://{host}:{port}{path}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        return {"error": f"HTTP {exc.code}: {exc.read().decode(errors='replace')}"}
    except urllib.error.URLError as exc:
        return {"error": f"connection failed (is llama-server running on {host}:{port}?): {exc.reason}"}
    except Exception as exc:  # pragma: no cover - defensive
        return {"error": str(exc)}


def resolve_lora_index(manifest: dict, adapter_name: str) -> int:
    """Map an adapter name to its server-side LoRA index.

    llama-server assigns indices in the order adapters were passed via
    ``--lora`` at launch. The manifest records that order in each adapter's
    ``server_index`` (default 0 for a single-adapter server).
    """
    adapters = manifest.get("adapters", {})
    if adapter_name not in adapters:
        raise KeyError(adapter_name)
    return int(adapters[adapter_name].get("server_index", 0))


def cmd_load(cfg: Config, adapter_name: str, scale: float) -> None:
    manifest = load_manifest(cfg.manifest_path)
    adapters = manifest.get("adapters", {})
    if adapter_name not in adapters:
        print(f"ERROR: unknown adapter '{adapter_name}'")
        print(f"Available: {', '.join(adapters) if adapters else 'none'}")
        print("Run: openlora-data-gen --adapter <name>  then  openlora-train --adapter <name>")
        sys.exit(1)

    gguf_path = cfg.lora_dir / f"{adapter_name}.gguf"
    if not gguf_path.exists():
        status = adapters[adapter_name].get("status", "unknown")
        print(f"ERROR: no GGUF found at {gguf_path} (adapter status: {status})")
        if status == "data-ready":
            print(f"Training data ready but adapter not yet trained: openlora-train --adapter {adapter_name}")
        elif status == "trained":
            print("Adapter trained but not converted. Run llama.cpp's convert_lora_to_gguf.py.")
        sys.exit(1)

    index = resolve_lora_index(manifest, adapter_name)
    print(f"Loading adapter: {adapter_name}")
    print(f"  Server index: {index}   Scale: {scale}   Server: {cfg.server_host}:{cfg.server_port}")

    # llama-server /lora POST body is the FULL adapter scale list. We set the
    # named adapter's index to the requested scale and leave others at 0.
    result = api_call(cfg.server_host, cfg.server_port, "POST", "/lora", [{"id": index, "scale": scale}])
    if "error" in result:
        print(f"FAILED: {result['error']}")
        sys.exit(1)
    print(f"OK — loaded {adapter_name} at index {index}, scale {scale}")
    print(f"  {result}")


def cmd_unload(cfg: Config) -> None:
    print(f"Unloading adapters from {cfg.server_host}:{cfg.server_port} (scale -> 0)...")
    # Unload = set every known adapter's scale to 0 (base model restored).
    manifest = load_manifest(cfg.manifest_path)
    indices = sorted(
        {int(a.get("server_index", 0)) for a in manifest.get("adapters", {}).values()} or {0}
    )
    body = [{"id": i, "scale": 0.0} for i in indices]
    result = api_call(cfg.server_host, cfg.server_port, "POST", "/lora", body)
    if "error" in result:
        print(f"FAILED: {result['error']}")
        sys.exit(1)
    print("OK — adapters at scale 0 (base model active)")


def cmd_status(cfg: Config) -> None:
    result = api_call(cfg.server_host, cfg.server_port, "GET", "/lora")
    if "error" in result:
        print(f"Server at {cfg.server_host}:{cfg.server_port}: {result['error']}")
        return
    loras = result if isinstance(result, list) else result.get("loras", [])
    active = [l for l in loras if float(l.get("scale", 0)) > 0]
    if not active:
        print(f"Server at {cfg.server_host}:{cfg.server_port}: no adapter active (base model)")
        return
    for l in active:
        print(
            f"Server at {cfg.server_host}:{cfg.server_port}: index {l.get('id')} "
            f"scale {l.get('scale')} path {l.get('path', '?')}"
        )


def cmd_list(cfg: Config) -> None:
    manifest = load_manifest(cfg.manifest_path)
    adapters = manifest.get("adapters", {})
    if not adapters:
        print("No adapters registered. Run: openlora-data-gen --adapter <name>")
        return

    print(f"\n{'Adapter':<28} {'Status':<14} {'Records':<9} {'Base model'}")
    print("-" * 78)
    for name, info in adapters.items():
        status = info.get("status", "unknown")
        if (cfg.lora_dir / f"{name}.gguf").exists():
            status = "gguf-ready"
        records = str(info.get("record_count", "?"))
        model = info.get("base_model", info.get("base_model_hf", "?"))
        print(f"{name:<28} {status:<14} {records:<9} {model}")

    print(f"\nGGUF adapters in {cfg.lora_dir}:")
    for f in sorted(cfg.lora_dir.glob("*.gguf")):
        size_mb = f.stat().st_size / 1024 / 1024
        print(f"  {f.name}  ({size_mb:.1f} MB)")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenLoRA Stage 4 — live adapter manager")
    parser.add_argument("--config", help="path to openlora.yaml")
    parser.add_argument("--host", help="llama-server host (overrides config)")
    parser.add_argument("--port", type=int, help="llama-server port (overrides config)")
    sub = parser.add_subparsers(dest="command")

    p_load = sub.add_parser("load", help="hot-load an adapter into the running server")
    p_load.add_argument("adapter")
    p_load.add_argument("--scale", type=float, default=1.0, help="LoRA scale factor (default 1.0)")

    sub.add_parser("unload", help="set all adapters to scale 0 (restore base)")
    sub.add_parser("status", help="show active adapter on the server")
    sub.add_parser("list", help="list adapters in the manifest")

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        sys.exit(0)

    cfg = Config.load(args.config)
    if args.host:
        cfg.server_host = args.host
    if args.port:
        cfg.server_port = args.port

    if args.command == "load":
        cmd_load(cfg, args.adapter, args.scale)
    elif args.command == "unload":
        cmd_unload(cfg)
    elif args.command == "status":
        cmd_status(cfg)
    elif args.command == "list":
        cmd_list(cfg)


if __name__ == "__main__":
    main()
