"""Manifest validator — schema, composition, and file-presence checks.

    openlora-validate list
    openlora-validate validate <name>
    openlora-validate composition
    openlora-validate check

Composition check enforces LAYER-RANGE ORTHOGONALITY for adapters that declare a
``target_layer_range``: two adapters whose layer ranges overlap will collide in
activation space when stacked. Keeping them disjoint (e.g. one on layers 0-15,
another on 16-31) avoids that interference.
"""

from __future__ import annotations

import argparse
import sys

from .config import Config
from .manifest import load_manifest

REQUIRED_FIELDS = {"status": str, "base_model": str}
OPTIONAL_VALIDATED = {
    "target_modules": list,
    "target_layer_range": list,
    "rank": int,
    "alpha": int,
    "is_mergeable": bool,
}


def validate_adapter(info: dict) -> list[str]:
    """Return a list of error strings for one adapter dict (empty == valid)."""
    errors: list[str] = []
    for field, typ in REQUIRED_FIELDS.items():
        if field not in info:
            errors.append(f"missing required field: {field}")
        elif not isinstance(info[field], typ):
            errors.append(f"{field}: expected {typ.__name__}, got {type(info[field]).__name__}")

    for field, typ in OPTIONAL_VALIDATED.items():
        if field not in info:
            continue
        val = info[field]
        if not isinstance(val, typ):
            errors.append(f"{field}: expected {typ.__name__}, got {type(val).__name__}")
            continue
        if field == "target_modules" and not val:
            errors.append("target_modules: must be a non-empty list")
        if field == "target_layer_range":
            if len(val) != 2:
                errors.append("target_layer_range: must be [start, end]")
            elif not all(isinstance(x, int) for x in val):
                errors.append("target_layer_range: values must be integers")
            elif val[0] > val[1]:
                errors.append(f"target_layer_range: start ({val[0]}) > end ({val[1]})")
        if field == "rank" and isinstance(val, int) and val <= 0:
            errors.append(f"rank: must be > 0, got {val}")
        if field == "alpha" and isinstance(val, int) and val <= 0:
            errors.append(f"alpha: must be > 0, got {val}")
    return errors


def ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """True if two inclusive [start, end] layer ranges overlap."""
    a_start, a_end = a
    b_start, b_end = b
    return not (a_end < b_start or b_end < a_start)


def find_composition_conflicts(adapters: dict) -> list[tuple[str, str, tuple, tuple]]:
    """Return pairwise conflicts among adapters that declare target_layer_range."""
    ranged: dict[str, tuple[int, int]] = {}
    for name, info in adapters.items():
        lr = info.get("target_layer_range")
        if lr and len(lr) == 2 and all(isinstance(x, int) for x in lr):
            ranged[name] = (lr[0], lr[1])

    conflicts: list[tuple[str, str, tuple, tuple]] = []
    names = list(ranged)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if ranges_overlap(ranged[a], ranged[b]):
                conflicts.append((a, b, ranged[a], ranged[b]))
    return conflicts


def cmd_list(cfg: Config) -> None:
    manifest = load_manifest(cfg.manifest_path)
    adapters = manifest.get("adapters", {})
    if not adapters:
        print("No adapters in manifest.")
        return
    print(f"\n{'Adapter':<28} {'Status':<14} {'Records':<9} {'Modules'}")
    print("-" * 80)
    for name, info in adapters.items():
        status = info.get("status", "unknown")
        if (cfg.lora_dir / f"{name}.gguf").exists():
            status = "gguf-ready"
        records = str(info.get("record_count", "?"))
        modules = ", ".join(info.get("target_modules", [])) or "-"
        print(f"{name:<28} {status:<14} {records:<9} {modules}")
    print()


def cmd_validate(cfg: Config, name: str) -> None:
    manifest = load_manifest(cfg.manifest_path)
    adapters = manifest.get("adapters", {})
    if name not in adapters:
        print(f"ERROR: adapter '{name}' not found. Available: {', '.join(adapters)}")
        sys.exit(1)
    errors = validate_adapter(adapters[name])
    print(f"\nValidating adapter: {name}")
    if errors:
        for e in errors:
            print(f"  ERROR: {e}")
        sys.exit(1)
    print("  OK — all fields valid")


def cmd_composition(cfg: Config) -> None:
    manifest = load_manifest(cfg.manifest_path)
    conflicts = find_composition_conflicts(manifest.get("adapters", {}))
    if not conflicts:
        print("  OK — no overlapping layer ranges")
        return
    for a, b, ar, br in conflicts:
        print(f"  CONFLICT: {a} [{ar[0]}-{ar[1]}] overlaps {b} [{br[0]}-{br[1]}]")
    sys.exit(1)


def cmd_check(cfg: Config) -> None:
    manifest = load_manifest(cfg.manifest_path)
    adapters = manifest.get("adapters", {})
    if not adapters:
        print("No adapters in manifest.")
        return
    print(f"\nManifest check: {cfg.manifest_path}\n  Adapters: {len(adapters)}\n")
    all_ok = True
    for name, info in adapters.items():
        errors = validate_adapter(info)
        gguf = (cfg.lora_dir / f"{name}.gguf").exists()
        files = "gguf" if gguf else ("data" if info.get("training_data") else "none")
        if errors:
            all_ok = False
            print(f"  {name}: FAIL — {'; '.join(errors)}")
        else:
            print(f"  {name}: OK (files: {files})")
    conflicts = find_composition_conflicts(adapters)
    print()
    if conflicts:
        all_ok = False
        for a, b, ar, br in conflicts:
            print(f"  CONFLICT: {a} [{ar[0]}-{ar[1]}] overlaps {b} [{br[0]}-{br[1]}]")
    else:
        print("  Composition: OK")
    if not all_ok:
        sys.exit(1)
    print("\nAll checks passed.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="OpenLoRA manifest validator")
    parser.add_argument("--config", help="path to openlora.yaml")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list")
    p_val = sub.add_parser("validate")
    p_val.add_argument("name")
    sub.add_parser("composition")
    sub.add_parser("check")
    args = parser.parse_args(argv)

    cfg = Config.load(args.config)
    if not args.command:
        parser.print_help()
        sys.exit(0)
    if args.command == "list":
        cmd_list(cfg)
    elif args.command == "validate":
        cmd_validate(cfg, args.name)
    elif args.command == "composition":
        cmd_composition(cfg)
    elif args.command == "check":
        cmd_check(cfg)


if __name__ == "__main__":
    main()
