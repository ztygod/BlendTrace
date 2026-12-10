"""Fit and evaluate method-shared SBI feature heads on the held-out FF++ methods."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .data import METHODS
from .feature_study import VAL_VIEWS, feature_path
from .runtime import RUNS, atomic_write, write_json


MODELS = ("sbi", "calibrated", "linear", "shared", "stable", "combined")
MAIN_MODEL = "combined"
MEDIAN_MODELS = ("sbi_median", "shared_median")
MINOR_SHARED_FRACTION = 0.05


def load_features(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    rows = manifest["rows"]
    for row in rows:
        with np.load(feature_path(directory, row), allow_pickle=False) as stored:
            row["features"] = stored["features"]
            row["sampled"] = int(stored["sampled"])
        row["valid"] = row["features"].shape[1]
        if row["valid"]:
            row["mean"] = row["features"].mean(axis=1)
    return manifest


def paired_differences(rows, view=0):
    originals = {r["subject"]: r["mean"][view] for r in rows if r["label"] == 0 and r["valid"]}
    differences = {}
    for method in METHODS:
        values = [
            r["mean"][view] - originals[r["subject"]]
            for r in rows if r["method"] == method and r["valid"] and r["subject"] in originals
        ]
        if values:
            differences[method] = np.stack(values)
    return differences


def fit_positive(features, labels):
    sample_weight = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (1 - labels).sum())
    penalty = 0.05

    def objective(parameter):
        logits = features @ parameter[:-1] + parameter[-1]
        loss = sample_weight @ (np.logaddexp(0, logits) - labels * logits)
        residual = sample_weight * (expit(logits) - labels)
        loss += 0.5 * penalty * (parameter[:-1] @ parameter[:-1])
        gradient = np.r_[features.T @ residual + penalty * parameter[:-1], residual.sum()]
        return loss, gradient

    initial = np.zeros(features.shape[1] + 1)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      bounds=[(0, None)] * features.shape[1] + [(None, None)])
    if not result.success:
        raise RuntimeError(f"Shared-head fitting failed: {result.message}")
    return result.x[:-1], result.x[-1]


def raw_head(scale, center, coefficients, intercept):
    weight = coefficients / scale
    return {"weight": weight, "bias": float(intercept - center @ weight)}


def fit_fold(rows, held_out, baseline, channel_count):
    rows = [row for row in rows if row["valid"] and row["method"] != held_out]
    clean = np.stack([row["mean"][0] for row in rows])
    jpeg = np.stack([row["mean"][1] for row in rows])
    labels = np.array([row["label"] for row in rows])
    center = clean[labels == 0].mean(axis=0)
    scale = np.maximum(clean[labels == 0].std(axis=0), 0.03)
    clean = (clean - center) / scale
    jpeg = (jpeg - center) / scale
    baseline_train = np.r_[clean, jpeg] @ (baseline["weight"] * scale)
    cal = LogisticRegression(C=1, class_weight="balanced").fit(baseline_train[:, None], np.tile(labels, 2))
    raw_calibrated = raw_head(scale, center, baseline["weight"] * scale * cal.coef_[0, 0], cal.intercept_[0])

    fit = LogisticRegression(C=1, class_weight="balanced", max_iter=1000).fit(clean, labels)
    models = {"sbi": baseline, "calibrated": raw_calibrated,
              "linear": raw_head(scale, center, fit.coef_[0], fit.intercept_[0])}

    differences = paired_differences(rows)
    effects = np.stack([np.median(differences[method] / scale, axis=0) for method in METHODS if method != held_out])
    directions = np.sign(effects[0])
    common = (directions != 0) & np.all(np.sign(effects) == directions, axis=0)
    minimum_effect = np.abs(effects).min(axis=0)
    drift = np.median(np.abs(clean - jpeg), axis=0)
    diagnostics = {"eligible": int(common.sum()), "matched_train": {method: len(values) for method, values in differences.items()}}

    for mode, stable in (("shared", False), ("stable", True)):
        rank = minimum_effect / (0.5 + drift) if stable else minimum_effect
        eligible = np.flatnonzero(common)
        order = eligible[np.argsort(-rank[eligible], kind="stable")]
        selected = order[:channel_count]
        if not len(selected):
            raise ValueError(f"No method-shared features for {held_out}")
        inputs = np.vstack((clean, jpeg)) if stable else clean
        fit_labels = np.tile(labels, 2) if stable else labels
        learned, bias = fit_positive(inputs[:, selected] * directions[selected], fit_labels)
        coefficients = np.zeros(clean.shape[1])
        coefficients[selected] = learned * directions[selected]
        models[mode] = raw_head(scale, center, coefficients, bias)
        diagnostics[mode] = {
            "channels": selected.tolist(), "directions": directions[selected].astype(int).tolist(),
            "scale": scale[selected].tolist(),
            "active_ids": selected[learned > 1e-8].tolist(),
            "active_channels": int((learned > 1e-8).sum()),
            "median_train_min_effect": float(np.median(minimum_effect[selected])),
            "median_train_jpeg_drift": float(np.median(drift[selected])),
        }

    stable = models["stable"]
    models["combined"] = {
        "weight": (raw_calibrated["weight"] + stable["weight"]) / 2,
        "bias": (raw_calibrated["bias"] + stable["bias"]) / 2,
    }
    return models, diagnostics


def verified_channels(evidence):
    """Summarize channels supported independently in all four held-out folds."""
    effects = {}
    for method in METHODS:
        stable = evidence[method]["stable"]
        active = set(stable["active_ids"])
        effects[method] = {
            channel: (direction, effect)
            for channel, direction, effect in zip(stable["channels"], stable["directions"], stable["held_out_effects"])
            if channel in active and effect > 0
        }

    verified = []
    for channel in set.intersection(*(set(values) for values in effects.values())):
        direction = {effects[method][channel][0] for method in METHODS}
        if len(direction) == 1:
            verified.append({
                "channel": channel, "direction": direction.pop(),
                "held_out_effects": {method: effects[method][channel][1] for method in METHODS},
            })
    return sorted(verified, key=lambda row: (-min(row["held_out_effects"].values()), row["channel"]))


def video_score(frames, head):
    if not len(frames):
        return 0.5
    logits = frames @ head["weight"] + head["bias"]
    if head.get("aggregation") == "median":
        return float(expit(np.median(logits)))
    return float(expit(logits).mean())


def temporal_heads(heads):
    original, calibrated, stable = (heads[name] for name in ("sbi", "calibrated", "stable"))
    fraction = MINOR_SHARED_FRACTION
    return {
        MEDIAN_MODELS[0]: {**original, "aggregation": "median"},
        MEDIAN_MODELS[1]: {"weight": (1 - fraction) * calibrated["weight"] + fraction * stable["weight"],
                           "bias": (1 - fraction) * calibrated["bias"] + fraction * stable["bias"],
                           "aggregation": "median"},
    }


def summarize(predictions):
    return {view: {model: {
        method: get_metrics([r for r in predictions if r["method_fold"] == method and r["view"] == view], model)
        for method in METHODS
    } for model in MODELS} for view in VAL_VIEWS}


def get_metrics(rows, model):
    labels = [row["label"] for row in rows]
    scores = [row[model] for row in rows]
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def confidence_intervals(predictions, seed, repeats=500, *, baseline="sbi", candidate=MAIN_MODEL):
    rng = np.random.default_rng(seed)
    groups = sorted({row["group"] for row in predictions})
    by_fold = {}
    for method in METHODS:
        for view in VAL_VIEWS:
            rows = [r for r in predictions if r["view"] == view and r["method_fold"] == method]
            group_index = {group: [i for i, row in enumerate(rows) if row["group"] == group] for group in groups}
            labels = np.array([r["label"] for r in rows])
            baseline_scores = np.array([r[baseline] for r in rows])
            improved = np.array([r[candidate] for r in rows])
            by_fold[method, view] = group_index, labels, baseline_scores, improved

    differences = {view: [] for view in VAL_VIEWS}
    for _ in range(repeats):
        picked = rng.choice(groups, len(groups), replace=True)
        for view in VAL_VIEWS:
            deltas = []
            for method in METHODS:
                indices, labels, base, proposed = by_fold[method, view]
                taken = [i for group in picked for i in indices[group]]
                deltas.append(roc_auc_score(labels[taken], proposed[taken]) - roc_auc_score(labels[taken], base[taken]))
            differences[view].append(np.mean(deltas))
    return {view: np.quantile(values, [0.025, 0.975]).tolist() for view, values in differences.items()}


def write_rows(path, rows):
    def write_csv(temporary):
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    atomic_write(path, write_csv)


def evaluate(directory, channel_count, repeats):
    manifest = load_features(directory)
    cfg = manifest["config"]
    train = [r for r in manifest["rows"] if r["split"] == "train"]
    validation = [r for r in manifest["rows"] if r["split"] == "val"]
    baseline = {"weight": np.asarray(manifest["baseline_weight"]), "bias": manifest["baseline_bias"]}
    validation_diffs = {view: paired_differences(validation, index) for index, view in enumerate(VAL_VIEWS)}
    heads, feature_evidence, predictions = {}, {}, []

    for method in METHODS:
        models, evidence = fit_fold(train, method, baseline, channel_count)
        for mode in ("shared", "stable"):
            channels = evidence[mode]["channels"]
            signs = np.array(evidence[mode]["directions"])
            held_out = validation_diffs["c23"][method][:, channels] * signs
            evidence[mode].update({
                "held_out_direction_agreement": float((np.median(held_out, axis=0) > 0).mean()),
                "held_out_pair_agreement": float((held_out > 0).mean()),
                "held_out_effects": (np.median(held_out, axis=0) / evidence[mode]["scale"]).tolist(),
                "direction_agreement_by_view": {
                    view: float((np.median(differences[method][:, channels] * signs, axis=0) > 0).mean())
                    for view, differences in validation_diffs.items()
                },
                "matched_validation": int(len(held_out)),
            })
        feature_evidence[method] = evidence
        heads[method] = {
            name: dict(weight=head["weight"].tolist(), bias=head["bias"])
            for name, head in models.items()
        }
        for row in validation:
            if row["label"] and row["method"] != method:
                continue
            for i, view in enumerate(row["views"]):
                predictions.append({
                    "method_fold": method, "group": row["group"], "subject": row["subject"],
                    "video": row["stem"], "label": row["label"], "view": view,
                    "sampled": row["sampled"], "valid": row["valid"],
                    **{name: video_score(row["features"][i], head) for name, head in models.items()},
                })

    metrics = summarize(predictions)
    aggregate = {}
    for view, views in metrics.items():
        aggregate[view] = {}
        for model, per_method in views.items():
            aggregate[view][model] = {
                "auc": float(np.mean([m["auc"] for m in per_method.values()])),
                "ap": float(np.mean([m["ap"] for m in per_method.values()])),
                "worst_auc": min(m["auc"] for m in per_method.values()),
            }

    results = {
        "config": cfg, "channel_count": channel_count, "main_model": MAIN_MODEL,
        "bootstrap_repeats": repeats,
        "feature_evidence": feature_evidence, "verified_channels": verified_channels(feature_evidence),
        "by_method": metrics, "macro": aggregate,
        "macro_auc_change_ci95": confidence_intervals(predictions, cfg["seed"], repeats),
        "coverage": {split: {
            "videos": len(rows), "no_face_videos": sum(r["valid"] == 0 for r in rows),
            "sampled_frames": sum(r["sampled"] for r in rows), "valid_frames": sum(r["valid"] for r in rows),
        } for split, rows in (("train", train), ("val", validation))},
    }
    write_rows(directory / "predictions.csv", predictions)
    write_json(directory / "heads.json", heads)
    write_json(directory / "metrics.json", results)
    for view, models in aggregate.items():
        print(view, {name: round(values["auc"] * 100, 2) for name, values in models.items()})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "shared-features")
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--bootstrap", type=int, default=500)
    args = parser.parse_args()
    if args.channels < 1 or args.bootstrap < 1:
        parser.error("--channels and --bootstrap must be positive")
    evaluate(args.out, args.channels, args.bootstrap)


if __name__ == "__main__":
    main()
