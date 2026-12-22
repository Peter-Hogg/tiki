"""Run TIKI's deterministic headless scientific benchmark suite across ablations.

Usage:
    python benchmarks/run_example_benchmark.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tiki.benchmark import format_benchmark_markdown, run_benchmark_suite


def main() -> int:
    parser = argparse.ArgumentParser(description='Run deterministic TIKI scientific agent benchmarks.')
    parser.add_argument('--json', type=str, default=None, help='Optional output JSON path.')
    args = parser.parse_args()

    results = run_benchmark_suite()
    print(format_benchmark_markdown(results))
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([r.to_dict() for r in results], indent=2), encoding='utf-8')
        print(f'\nWrote JSON results to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
