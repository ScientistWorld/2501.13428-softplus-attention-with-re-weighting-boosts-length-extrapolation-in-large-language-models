#!/usr/bin/env python3
"""Held-out test-slice scorer for length extrapolation outputs.

This file duplicates the small amount of parsing logic used by eval/train so
the two evaluation slices are independently runnable and do not import from
each other.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_LENGTH_METRICS = ("val_loss_2k", "val_loss_8k")


def _as_float(value: Any, metric_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric {metric_name!r} must be numeric; got {value!r}") from exc


def extract_metrics(raw: dict[str, Any], method_name: str | None = None) -> dict[str, float]:
    """Extract held-out test-slice metrics from any supported raw result shape."""
    if "experiments" in raw:
        experiment = raw.get("experiments", {}).get("length_extrapolation", {})
        results = experiment.get("results", {})
        if method_name and method_name in results:
            raw = results[method_name]
        elif len(results) == 1:
            raw = next(iter(results.values()))
        else:
            raise ValueError(
                "Input scores file contains multiple methods; pass a method_name "
                "that matches one length_extrapolation result."
            )
    elif "length_extrapolation" in raw:
        raw = raw["length_extrapolation"]

    metrics = {name: _as_float(raw[name], name) for name in REQUIRED_LENGTH_METRICS}
    start = metrics["val_loss_2k"]
    end = metrics["val_loss_8k"]
    metrics["loss_range_test_2k_to_8k"] = abs(end - start)
    metrics["relative_loss_increase_test_2k_to_8k"] = (end - start) / max(abs(start), 1e-12)
    return metrics


def write_scores(raw_metrics_path: str, method_name: str, output_path: str) -> dict[str, Any]:
    raw = json.loads(Path(raw_metrics_path).read_text(encoding="utf-8"))
    metrics = extract_metrics(raw, method_name=method_name)
    scores = {
        "experiments": {
            "length_extrapolation": {
                "results": {
                    method_name: metrics,
                }
            }
        }
    }
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the held-out test length-extrapolation slice.")
    parser.add_argument("raw_metrics_json", help="JSON file containing raw metric values")
    parser.add_argument("method_name", help="Name to use under experiments.length_extrapolation.results")
    parser.add_argument("output", help="Path for the scores_test.json-compatible output")
    args = parser.parse_args()

    scores = write_scores(args.raw_metrics_json, args.method_name, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
