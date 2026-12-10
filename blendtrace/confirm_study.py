"""Evaluate frozen temporal aggregation on previously unused FF++ validation pairs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import METHODS
from .feature_study import VAL_VIEWS
from .runtime import RUNS, write_json
from .shared_features import (MEDIAN_MODELS, MINOR_SHARED_FRACTION, confidence_intervals,
                              get_metrics, load_features, temporal_heads, video_score, write_rows)


def score_confirmation(study, out, repeats=500):
    original = json.loads((study / "manifest.json").read_text())
    confirmation = load_features(out)
    cfg, reference = confirmation["config"], original["config"]
    for key in ("checkpoint_sha256", "frames", "retina_size", "image_size", "device", "retina_device", "validation_views"):
        if cfg[key] != reference[key]:
            raise ValueError(f"Confirmation setting differs: {key}")
    subjects = {row["subject"] for row in confirmation["rows"]}
    if subjects.intersection(row["subject"] for row in original["rows"]):
        raise ValueError("Confirmation overlaps study fitting or development validation")

    heads_data = (study / "heads.json").read_bytes()
    all_heads = json.loads(heads_data)
    models = ("sbi", *MEDIAN_MODELS)
    predictions = []
    for method in METHODS:
        heads = {key: {"weight": np.asarray(value["weight"]), "bias": value["bias"]}
                 for key, value in all_heads[method].items()}
        heads.update(temporal_heads(heads))
        for row in confirmation["rows"]:
            if row["label"] and row["method"] != method:
                continue
            for i, view in enumerate(row["views"]):
                predictions.append({
                    "method_fold": method, "group": row["group"], "video": row["stem"],
                    "label": row["label"], "view": view, "valid": row["valid"],
                    **{model: video_score(row["features"][i], heads[model]) for model in models},
                })

    metrics = {}
    for view in VAL_VIEWS:
        metrics[view] = {}
        for model in models:
            methods = {method: get_metrics(
                [row for row in predictions if row["view"] == view and row["method_fold"] == method], model)
                for method in METHODS}
            metrics[view][model] = {
                **{key: float(np.mean([stats[key] for stats in methods.values()])) for key in ("auc", "ap")},
                "worst_auc": min(stats["auc"] for stats in methods.values()), "by_method": methods,
            }
    results = {
        "config": cfg, "model_sha256": hashlib.sha256(heads_data).hexdigest(),
        "videos": len(confirmation["rows"]), "macro": metrics, "shared_head_fraction": MINOR_SHARED_FRACTION,
        "macro_auc_change_ci95": {
            name: confidence_intervals(predictions, cfg["seed"], repeats, candidate=name)
            for name in MEDIAN_MODELS
        },
        "shared_increment_ci95": confidence_intervals(predictions, cfg["seed"], repeats,
                                                       baseline=MEDIAN_MODELS[0], candidate=MEDIAN_MODELS[1]),
    }
    write_rows(out / "predictions.csv", predictions)
    write_json(out / "metrics.json", results)
    for view, values in metrics.items():
        print(view, {name: round(results["auc"] * 100, 2) for name, results in values.items()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=RUNS / "shared-features")
    parser.add_argument("--out", type=Path, default=RUNS / "shared-features" / "confirmation")
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    score_confirmation(args.study, args.out, args.bootstrap)


if __name__ == "__main__":
    main()
