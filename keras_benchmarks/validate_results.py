import argparse
import json
import math
import sys
from dataclasses import MISSING
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from types import UnionType
from typing import get_args
from typing import get_origin
from typing import get_type_hints

from keras_benchmarks.results import SCHEMA_VERSION
from keras_benchmarks.results import BenchmarkResult
from keras_benchmarks.results import format_result_filename
from keras_benchmarks.results import format_result_month

_FIELD_TYPES = get_type_hints(BenchmarkResult)
_REQUIRED_FIELDS = {
    field.name
    for field in fields(BenchmarkResult)
    if field.default is MISSING and field.default_factory is MISSING
} | {"schema_version"}


def _matches_type(value: object, annotation: object) -> bool:
    origin = get_origin(annotation)
    if origin is UnionType:
        return any(
            _matches_type(value, option) for option in get_args(annotation)
        )
    if origin is list:
        (item_type,) = get_args(annotation)
        return isinstance(value, list) and all(
            _matches_type(item, item_type) for item in value
        )
    if annotation is float:
        return type(value) is int or (
            type(value) is float and math.isfinite(value)
        )
    return type(value) is annotation


def validate_result_file(path: Path, results_dir: Path) -> None:
    """Raise ValueError if the record or its location violates the schema."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")

    missing = _REQUIRED_FIELDS - payload.keys()
    if missing:
        raise ValueError(
            f"missing required fields: {', '.join(sorted(missing))}"
        )
    unknown = payload.keys() - _FIELD_TYPES.keys()
    if unknown:
        raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")

    for name, value in payload.items():
        annotation = _FIELD_TYPES[name]
        if not _matches_type(value, annotation):
            expected = (
                annotation.__name__
                if isinstance(annotation, type)
                else annotation
            )
            raise ValueError(f"field {name!r} must have type {expected}")

    if payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION}")

    result = BenchmarkResult(**payload)
    try:
        date = datetime.fromisoformat(result.date)
        month = format_result_month(result.date) if date.tzinfo else None
    except (ValueError, OverflowError) as error:
        raise ValueError(
            "field 'date' must be an ISO 8601 timestamp"
        ) from error
    if month is None:
        raise ValueError("field 'date' must include a timezone offset")

    expected_path = results_dir / month / format_result_filename(result)
    if path.absolute() != expected_path.absolute():
        raise ValueError(f"expected path {expected_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate per-run benchmark result JSON files."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Directory containing result files (default: results).",
    )
    results_dir = parser.parse_args(argv).results_dir
    if results_dir.exists() and not results_dir.is_dir():
        parser.error(f"{results_dir} must be a directory")

    paths = sorted(results_dir.rglob("*.json"))
    failed = False
    for path in paths:
        try:
            validate_result_file(path, results_dir)
        except (OSError, ValueError) as error:
            print(f"{path}: {error}", file=sys.stderr)
            failed = True

    if failed:
        return 1
    print(f"Validated {len(paths)} benchmark result file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
