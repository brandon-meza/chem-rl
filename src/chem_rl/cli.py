"""Command line: `chem-rl build` for now; the model commands arrive with the GPU steps."""
from __future__ import annotations

import argparse
import json
import pathlib


def main() -> None:
    p = argparse.ArgumentParser(prog="chem-rl", description="chemistry questions with checkable answers")
    p.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[2],
                   help="repository root (default: the installed source tree)")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write data/<split>.jsonl and results/dataset_audit.json")
    b.add_argument("--per-task", type=int, default=500)
    b.add_argument("--molecules", type=int, default=60_000)
    b.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.command == "build":
        from .build import run_build
        audit = run_build(a.root, per_task=a.per_task, molecules=a.molecules, seed=a.seed)
        print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
