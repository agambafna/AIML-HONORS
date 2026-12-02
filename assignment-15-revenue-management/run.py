"""Command-line entry point for the Dynamic Revenue Management & Elasticity System."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow direct execution `python run.py` without editable install
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from revenue_management.config import RANDOM_SEED, ensure_directories  # noqa: E402
from revenue_management.data_generator import generate_all_datasets  # noqa: E402
from revenue_management.pipeline import (  # noqa: E402
    run_full_pipeline,
    run_unit1,
    run_unit2,
    run_unit3,
    run_unit4,
    run_unit5,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic Airline & Hospitality Revenue Management and Price Elasticity System"
    )
    parser.add_argument(
        "--unit",
        type=int,
        choices=[1, 2, 3, 4, 5],
        default=None,
        help="Run a single unit (1-5). Omit to execute the complete integrated workflow.",
    )
    parser.add_argument(
        "--generate-data",
        action="store_true",
        help="Regenerate synthetic datasets before running.",
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Generate synthetic datasets and exit.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_directories()

    if args.data_only:
        paths = generate_all_datasets(seed=RANDOM_SEED)
        print(f"Generated {len(paths)} synthetic datasets successfully.")
        return 0

    if args.generate_data:
        generate_all_datasets(seed=RANDOM_SEED)

    try:
        if args.unit is None:
            run_full_pipeline(force_regenerate=False)
        elif args.unit == 1:
            run_unit1()
        elif args.unit == 2:
            run_unit2()
        elif args.unit == 3:
            run_unit3()
        elif args.unit == 4:
            run_unit4()
        elif args.unit == 5:
            run_unit5()
    except Exception as exc:
        target = f"Unit {args.unit}" if args.unit else "Full Pipeline"
        print(f"[ERROR] {target} failed ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
