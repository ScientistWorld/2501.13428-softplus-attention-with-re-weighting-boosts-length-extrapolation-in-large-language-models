#!/usr/bin/env python3
"""Visible train-slice scorer for all experiments.

This scorer extracts metrics from the train-visible slice of each experiment.
It enumerates all methods from the input and scores each one.

Train slices:
- length_extrapolation: val_loss_1k, val_loss_4k (visible training contexts)
- passkey_retrieval: accuracy_1k, accuracy_1k5 (visible shorter contexts)
- downstream_tasks: common benchmarks (arc_e, arc_c, hellaswag, piqa)
"""

from __future__ import annotations

import argparse
import json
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


def score_length_extrapolation_train(raw: dict[str, Any], methods: list[str]) -> dict[str, dict]:
    results = {}
    for method in methods:
        data = get_method_data(raw, "length_extrapolation", method)
        val_loss_1k = _as_float(data["val_loss_1k"], "val_loss_1k")
        val_loss_2k = _as_float(data["val_loss_2k"], "val_loss_2k")
        val_loss_4k = _as_float(data["val_loss_4k"], "val_loss_4k")
        val_loss_8k = _as_float(data["val_loss_8k"], "val_loss_8k")
        results[method] = {
            "val_loss_1k": val_loss_1k,
            "val_loss_4k": val_loss_4k,
            # Shared primary metric key — instantiated on visible train probe range.
            "loss_range_1k_to_8k": abs(val_loss_4k - val_loss_1k),
            "loss_range_train_1k_to_4k": abs(val_loss_4k - val_loss_1k),
            "relative_loss_increase_train_1k_to_4k": (val_loss_4k - val_loss_1k) / max(abs(val_loss_1k), 1e-12),
            # Anti-shortcut: per-token slope in train slice (1k→4k).
            "loss_slope_per_1k_train": (val_loss_4k - val_loss_1k) / 3.0,
            # Anti-shortcut: compare train-slope to test-slope (2k→8k from same data).
            # A method that gamed train would show a large gap (steep test slope, flat train slope).
            "cross_slice_slope_gap": (
                (val_loss_8k - val_loss_2k) / 6.0 - (val_loss_4k - val_loss_1k) / 3.0
            ),
        }
    return results


def score_passkey_retrieval_train(raw: dict[str, Any], methods: list[str]) -> dict[str, dict]:
    results = {}
    for method in methods:
        data = get_method_data(raw, "passkey_retrieval", method)
        if not data:
            continue
        acc_1k = _as_float(data["accuracy_1k"], "accuracy_1k")
        acc_1k5 = _as_float(data["accuracy_1k5"], "accuracy_1k5")
        results[method] = {
            "accuracy_1k": acc_1k,
            "accuracy_1k5": acc_1k5,
            "train_accuracy_avg_1k_1k5": (acc_1k + acc_1k5) / 2.0,
            "train_passkey_stability_1k_to_1k5": acc_1k - acc_1k5,
        }
    return results


def score_downstream_tasks_train(raw: dict[str, Any], methods: list[str]) -> dict[str, dict]:
    common_metrics = ["arc_e", "arc_c", "hellaswag", "piqa"]
    results = {}
    for method in methods:
        data = get_method_data(raw, "downstream_tasks", method)
        if not data:
            continue
        values = {m: _as_float(data[m], m) for m in common_metrics if m in data}
        if not values:
            continue
        avg = sum(values.values()) / len(values)
        min_val = min(values.values())
        results[method] = {
            "arc_e": values.get("arc_e", 0.0),
            "arc_c": values.get("arc_c", 0.0),
            "hellaswag": values.get("hellaswag", 0.0),
            "piqa": values.get("piqa", 0.0),
            "train_downstream_avg_common": avg,
            "train_downstream_min_common": min_val,
        }
    return results


def write_scores(raw_metrics_path: str, output_path: str) -> dict[str, Any]:
    raw = json.loads(Path(raw_metrics_path).read_text(encoding="utf-8"))

    scorers = {
        "length_extrapolation": lambda: score_length_extrapolation_train(
            raw, get_all_methods_from_experiment(raw, "length_extrapolation")),
        "passkey_retrieval": lambda: score_passkey_retrieval_train(
            raw, get_all_methods_from_experiment(raw, "passkey_retrieval")),
        "downstream_tasks": lambda: score_downstream_tasks_train(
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
            print(f"Warning: Could not score {exp_name} train slice: {e}")
            continue

    scores = {"experiments": results, "slice": "train"}
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score train slices for all experiments.")
    parser.add_argument("raw_metrics_json", help="JSON file containing raw metric values")
    parser.add_argument("output", nargs="?", default="/home/user/scoring/scores_train.json",
                        help="Path for the scores_train.json-compatible output")
    args = parser.parse_args()

    scores = write_scores(args.raw_metrics_json, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
