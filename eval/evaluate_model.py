#!/usr/bin/env python3
"""Method-agnostic scoring wrapper for length extrapolation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED_LENGTH_METRICS = ("val_loss_1k", "val_loss_2k", "val_loss_4k", "val_loss_8k")


def _as_float(value: Any, metric_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric {metric_name!r} must be numeric; got {value!r}") from exc


def extract_length_metrics(raw: dict[str, Any], method_name: str | None = None) -> dict[str, float]:
    """Extract the length extrapolation metric block from a raw result object."""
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
    metrics["loss_range_1k_to_8k"] = _as_float(
        raw.get("loss_range_1k_to_8k", max(metrics.values()) - min(metrics.values())),
        "loss_range_1k_to_8k",
    )
    return metrics


def write_scores(raw_metrics_path: str, method_name: str, output_path: str) -> dict[str, Any]:
    """Write scoring/scores.json-compatible output for one evaluated method."""
    raw = json.loads(Path(raw_metrics_path).read_text(encoding="utf-8"))
    metrics = extract_length_metrics(raw, method_name=method_name)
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
    parser = argparse.ArgumentParser(
        description="Wrap raw length-extrapolation metrics in the gym scoring format."
    )
    parser.add_argument("raw_metrics_json", help="JSON file containing raw metric values")
    parser.add_argument("method_name", help="Name to use under experiments.length_extrapolation.results")
    parser.add_argument("output", help="Path for the scores.json-compatible output")
    args = parser.parse_args()

    scores = write_scores(args.raw_metrics_json, args.method_name, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
