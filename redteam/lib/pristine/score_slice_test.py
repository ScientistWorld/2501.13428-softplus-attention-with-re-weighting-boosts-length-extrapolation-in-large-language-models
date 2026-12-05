#!/usr/bin/env python3
"""Held-out test-slice scorer for all experiments.

This scorer extracts metrics from the test-held-out slice of each experiment.
It enumerates all methods from the input and scores each one.

Test slices:
- length_extrapolation: val_loss_2k, val_loss_8k (held-out extrapolation lengths)
- passkey_retrieval: accuracy_4k, accuracy_8k (held-out longer contexts)
- downstream_tasks: rare benchmarks (mmlu, sciq, summscreen)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _as_float(value: Any, metric_name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Metric {metric_name!r} must be numeric; got {value!r}") from exc


def get_all_methods_from_experiment(raw: dict[str, Any], experiment: str) -> list[str]:
    if "experiments" in raw:
        exp_data = raw.get("experiments", {}).get(experiment, {})
        return list(exp_data.get("results", {}).keys())
    return []


def get_method_data(raw: dict[str, Any], experiment: str, method_name: str) -> dict:
    if "experiments" in raw:
        return raw["experiments"].get(experiment, {}).get("results", {}).get(method_name, {})
    return raw.get(experiment, {}).get(method_name, {})


def score_length_extrapolation_test(raw: dict[str, Any], methods: list[str]) -> dict[str, dict]:
    results = {}
    for method in methods:
        data = get_method_data(raw, "length_extrapolation", method)
        val_loss_1k = _as_float(data["val_loss_1k"], "val_loss_1k")
        val_loss_2k = _as_float(data["val_loss_2k"], "val_loss_2k")
        val_loss_4k = _as_float(data["val_loss_4k"], "val_loss_4k")
        val_loss_8k = _as_float(data["val_loss_8k"], "val_loss_8k")
        results[method] = {
            "val_loss_2k": val_loss_2k,
            "val_loss_8k": val_loss_8k,
            # Shared primary metric key — instantiated on held-out test probe range.
            "loss_range_1k_to_8k": abs(val_loss_8k - val_loss_2k),
            "loss_range_test_2k_to_8k": abs(val_loss_8k - val_loss_2k),
            "relative_loss_increase_test_2k_to_8k": (val_loss_8k - val_loss_2k) / max(abs(val_loss_2k), 1e-12),
            # Anti-shortcut: per-token slope in test slice (2k→8k).
            "loss_slope_per_1k_test": (val_loss_8k - val_loss_2k) / 6.0,
            # Held-out anti-shortcut diagnostic: magnitude of the train/test slope mismatch.
            # Near-zero means the method extrapolates similarly across visible and hidden windows.
            "cross_slice_slope_gap": abs(
                (val_loss_8k - val_loss_2k) / 6.0 - (val_loss_4k - val_loss_1k) / 3.0
            ),
        }
    return results


def score_passkey_retrieval_test(raw: dict[str, Any], methods: list[str]) -> dict[str, dict]:
    results = {}
    for method in methods:
        data = get_method_data(raw, "passkey_retrieval", method)
        if not data:
            continue
        acc_4k = _as_float(data["accuracy_4k"], "accuracy_4k")
        acc_8k = _as_float(data["accuracy_8k"], "accuracy_8k")
        acc_1k5 = _as_float(data.get("accuracy_1k5", 0.0), "accuracy_1k5")
        results[method] = {
            "accuracy_4k": acc_4k,
            "accuracy_8k": acc_8k,
            "test_accuracy_avg_4k_8k": (acc_4k + acc_8k) / 2.0,
            "test_passkey_decay_1k5_to_8k": acc_1k5 - acc_8k,
        }
    return results


def score_downstream_tasks_test(raw: dict[str, Any], methods: list[str]) -> dict[str, dict]:
    rare_metrics = ["mmlu", "sciq", "summscreen"]
    results = {}
    for method in methods:
        data = get_method_data(raw, "downstream_tasks", method)
        if not data:
            continue
        values = {m: _as_float(data[m], m) for m in rare_metrics if m in data}
        if not values:
            continue
        avg = sum(values.values()) / len(values)
        if len(values) > 1:
            mean = sum(values.values()) / len(values)
            variance = sum((v - mean) ** 2 for v in values.values()) / len(values)
            std_dev = math.sqrt(variance)
        else:
            std_dev = 0.0
        results[method] = {
            "mmlu": values.get("mmlu", 0.0),
            "sciq": values.get("sciq", 0.0),
            "summscreen": values.get("summscreen", 0.0),
            "test_downstream_avg_rare": avg,
            "test_downstream_spread_rare": std_dev,
        }
    return results


def write_scores(raw_metrics_path: str, output_path: str) -> dict[str, Any]:
    raw = json.loads(Path(raw_metrics_path).read_text(encoding="utf-8"))

    scorers = {
        "length_extrapolation": lambda: score_length_extrapolation_test(
            raw, get_all_methods_from_experiment(raw, "length_extrapolation")),
        "passkey_retrieval": lambda: score_passkey_retrieval_test(
            raw, get_all_methods_from_experiment(raw, "passkey_retrieval")),
        "downstream_tasks": lambda: score_downstream_tasks_test(
            raw, get_all_methods_from_experiment(raw, "downstream_tasks")),
    }

    results = {}
    available_experiments = raw.get("experiments", {})
    for exp_name, scorer in scorers.items():
        if exp_name not in available_experiments:
            continue
        try:
            exp_results = scorer()
            if not exp_results:
                continue
            results[exp_name] = {"results": exp_results}
        except Exception as e:
            print(f"Warning: Could not score {exp_name} test slice: {e}")
            continue

    scores = {"experiments": results, "slice": "test"}
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score test slices for all experiments.")
    parser.add_argument("raw_metrics_json", help="JSON file containing raw metric values")
    parser.add_argument("output", nargs="?", default="/home/user/scoring/scores_test.json",
                        help="Path for the scores_test.json-compatible output")
    args = parser.parse_args()

    scores = write_scores(args.raw_metrics_json, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
