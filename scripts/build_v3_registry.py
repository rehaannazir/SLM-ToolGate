"""Build or verify the immutable V3 model registry (no model modification)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from slm_toolgate.registry import (  # noqa: E402
    DEFAULT_REGISTRY_PATH,
    RegistryError,
    build_default_record,
    register_record,
    verify_registry,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        result = verify_registry(args.path)
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    try:
        record = build_default_record(ROOT)
        registry = register_record(
            record, args.path, allow_existing_identical=True
        )
        result = verify_registry(args.path)
    except RegistryError as exc:
        print(f"[FAILED] {exc}")
        return 2
    payload = {
        "status": "COMPLETE" if result["ok"] else "FAILED",
        "path": str(args.path.relative_to(ROOT)).replace("\\", "/"),
        "entries": len(registry.get("entries", [])),
        "verification": result,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[{payload['status']}] model registry {payload['path']}: "
            f"{result['entries_verified']}/{result['entries_total']} entries verified"
        )
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
