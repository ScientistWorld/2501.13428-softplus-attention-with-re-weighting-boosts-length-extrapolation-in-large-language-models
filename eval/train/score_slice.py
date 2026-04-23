#!/usr/bin/env python3
"""Visible train-slice scorer for length extrapolation outputs.

This scorer is intentionally method-agnostic: it consumes the same raw metric
JSON accepted by scripts/evaluate.sh and writes a scores_train.json-compatible file.
It enumerates all methods from the input and scores each one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_LENGTH_METRICS = ("val_loss_1k", "val_loss_4k")


def _as_float(value: Any, metric_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric {metric_name!r} must be numeric; got {value!r}") from exc


def extract_metrics_for_method(raw: dict[str, Any], method_name: str) -> dict[str, float]:
    """Extract train-slice metrics for a specific method."""
    if "experiments" in raw:
        experiment = raw.get("experiments", {}).get("length_extrapolation", {})
        results = experiment.get("results", {})
        method_data = results.get(method_name)
        if method_data is None:
            raise ValueError(f"Method {method_name!r} not found in results. Available: {list(results.keys())}")
    elif "length_extrapolation" in raw:
        method_data = raw["length_extrapolation"].get(method_name)
        if method_data is None:
            raise ValueError(f"Method {method_name!r} not found in length_extrapolation")
    else:
        method_data = raw

    metrics = {name: _as_float(method_data[name], name) for name in REQUIRED_LENGTH_METRICS}
    start = metrics["val_loss_1k"]
    end = metrics["val_loss_4k"]
    metrics["loss_range_train_1k_to_4k"] = abs(end - start)
    metrics["relative_loss_increase_train_1k_to_4k"] = (end - start) / max(abs(start), 1e-12)
    return metrics


def get_all_methods(raw: dict[str, Any]) -> list[str]:
    """Extract all method names from the raw metrics."""
    if "experiments" in raw:
        return list(raw.get("experiments", {}).get("length_extrapolation", {}).get("results", {}).keys())
    elif "length_extrapolation" in raw:
        # Simple dict structure, treat all numeric keys as metrics for a single method
        return ["_single"]
    else:
        return []


def write_scores(raw_metrics_path: str, output_path: str) -> dict[str, Any]:
    """Score all methods from the raw metrics file and write to output."""
    raw = json.loads(Path(raw_metrics_path).read_text(encoding="utf-8"))

    all_results = {}

    # Get all methods from the length_extrapolation experiment
    if "experiments" in raw:
        length_exp = raw.get("experiments", {}).get("length_extrapolation", {})
        methods = list(length_exp.get("results", {}).keys())
    else:
        methods = []

    if not methods:
        raise ValueError(f"No methods found in {raw_metrics_path}")

    for method_name in methods:
        try:
            metrics = extract_metrics_for_method(raw, method_name)
            all_results[method_name] = metrics
        except Exception as e:
            print(f"Warning: Could not extract metrics for {method_name}: {e}")
            continue

    scores = {
        "experiments": {
            "length_extrapolation": {
                "results": all_results
            }
        },
        "slice": "train"
    }
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the visible train length-extrapolation slice.")
    parser.add_argument("raw_metrics_json", help="JSON file containing raw metric values")
    parser.add_argument("output", nargs="?", default="/home/user/scoring/scores_train.json",
                        help="Path for the scores_train.json-compatible output")
    args = parser.parse_args()

    scores = write_scores(args.raw_metrics_json, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
