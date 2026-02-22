from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archery video decomposition and skeleton diff tool")
    parser.add_argument(
        "--config",
        default="cli-configs/default.yaml",
        help="Path to YAML config file (business parameters must stay in YAML)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate config and output paths only")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        summary = run_pipeline(cfg, dry_run=args.dry_run, verbose=args.verbose)
    except Exception as exc:  # noqa: BLE001
        print(f"[archer-video] ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
