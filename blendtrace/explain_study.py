"""Evaluate faithful spatial explanations and regional evidence on fixed FF++ frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .data import METHODS
from .feature_study import feature_path
from .runtime import RUNS, WEIGHTS, configure_runtime, write_json
from .shared_features import MAIN_MODEL, write_rows


def positive_hotspot(heat, shape, fraction=0.15):
    import cv2

    pixels = cv2.resize(heat, (shape[1], shape[0])).ravel()
    count = round(fraction * len(pixels))
    order = np.argsort(-pixels, kind="stable")[:count]
    mask = np.zeros(len(pixels), dtype=bool)
    mask[order] = True
    return mask.reshape(shape)


def occluded_crops(crop, mask, rng, count=5):
    import cv2

    soft = cv2.GaussianBlur(crop, (0, 0), 12)
    shifts = [(0, 0)] + [tuple(rng.integers(1, size, size=1)[0] for size in mask.shape) for _ in range(count)]
    return [np.where(np.roll(mask, shift, axis=(0, 1))[:, :, None], soft, crop) for shift in shifts]


def feature_grid(scorer, crop):
    import cv2
    import torch

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    with torch.inference_mode():
        batch = torch.from_numpy(rgb[None]).to(scorer.device, dtype=torch.float32).div_(255)
        return scorer.model.net.extract_features(batch)[0].cpu().numpy()


def contribution_grid(weight, spatial):
    return np.einsum("c,chw->hw", weight, spatial)


def face_regions(crop, detect, landmarks):
    import cv2

    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    faces = detect(grey, 0)
    if not faces:
        return None
    largest = max(faces, key=lambda box: box.area())
    points = np.array([(point.x, point.y) for point in landmarks(grey, largest).parts()[:68]])
    hull = np.zeros(grey.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(points).astype(np.int32), 1)
    width = max(5, round(largest.width() * 0.07))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * width + 1, 2 * width + 1))
    outside = cv2.dilate(hull, kernel) == 0
    inside = cv2.erode(hull, kernel) == 1
    return {"boundary": ~(outside | inside), "interior": inside, "outside": outside}


def region_enrichment(grid, regions):
    import cv2

    if regions is None:
        return {}
    first = next(iter(regions.values()))
    positive = cv2.resize(np.maximum(grid, 0), (first.shape[1], first.shape[0]))
    global_mean = float(positive.mean())
    if global_mean <= 1e-8:
        return {}
    return {key: float(positive[region].mean() / global_mean) for key, region in regions.items() if region.any()}


def explain_frame(scorer, crop, heads, regions, rng):
    from .feature_study import pooled_features
    from .qualitative import cam_heatmap
    import cv2

    spatial = feature_grid(scorer, crop)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)
    baseline_heat = cam_heatmap(scorer, rgb)
    candidate_heat = cam_heatmap(scorer, rgb, linear_weight=heads[MAIN_MODEL]["weight"])
    grids = {
        name: contribution_grid(np.asarray(heads[name]["weight"]), spatial)
        for name in (MAIN_MODEL, "stable")
    }
    masks = {
        "sbi": positive_hotspot(baseline_heat, crop.shape[:2]),
        "same_head_gradcam": positive_hotspot(candidate_heat, crop.shape[:2]),
        MAIN_MODEL: positive_hotspot(grids[MAIN_MODEL], crop.shape[:2]),
    }
    # Reuse matched random translations for a fair occlusion comparison.
    occlusion_seed = rng.integers(2**32)
    perturbations = [crop] + [
        changed for mode in masks
        for changed in occluded_crops(crop, masks[mode], np.random.default_rng(occlusion_seed))
    ]
    features = pooled_features(scorer, perturbations)
    measures = {}
    for i, name in enumerate(masks):
        head = heads["sbi" if name == "sbi" else MAIN_MODEL]
        weight = np.asarray(head["weight"])
        before = features[0] @ weight + head["bias"]
        after = features[1 + 6 * i:7 + 6 * i] @ weight + head["bias"]
        drop = expit(before) - expit(after)
        measures[name] = {"hotspot": float(drop[0]), "random": float(drop[1:].mean()), "win": bool(drop[0] > drop[1:].mean())}
    weight = np.asarray(heads[MAIN_MODEL]["weight"])
    measured_logit = features[0] @ weight + heads[MAIN_MODEL]["bias"]
    rebuilt_logit = grids[MAIN_MODEL].mean() + heads[MAIN_MODEL]["bias"]
    return measures, region_enrichment(grids["stable"], regions), float(abs(measured_logit - rebuilt_logit)), grids, baseline_heat


def save_example(path, crop, baseline, shared):
    import cv2

    from .qualitative import _write_png, blend_heatmap

    heat = np.maximum(shared, 0)
    heat /= max(1e-8, float(heat.max()))
    result = np.hstack([crop, blend_heatmap(crop, baseline), blend_heatmap(crop, heat)])
    _write_png(path, result)


def run(directory, per_method, device, landmarks_path):
    configure_runtime()
    import cv2
    import dlib
    import torch

    from .inference import Scorer

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest = json.loads((directory / "manifest.json").read_text())
    heads = json.loads((directory / "heads.json").read_text())
    cfg = manifest["config"]
    scorer = Scorer(Path(cfg["checkpoint"]), device, retina_device="cpu", retina_size=cfg["retina_size"])
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(landmarks_path))
    rng = np.random.default_rng(cfg["seed"] + 1)
    validation = [row for row in manifest["rows"] if row["split"] == "val"]
    originals = {row["subject"]: row for row in validation if not row["label"]}
    samples, examples, selected_rows = [], {}, {}

    for method in METHODS:
        fakes = {row["group"]: row for row in validation if row["method"] == method}
        selected = sorted(rng.choice(sorted(fakes), size=min(per_method, len(fakes)), replace=False))
        selected_rows[method] = []
        for group in selected:
            fake = fakes[group]
            for entry in (fake, originals[fake["subject"]]):
                with np.load(feature_path(directory, entry), allow_pickle=False) as archive:
                    crop = archive["crop"]
                    indices = archive["indices"]
                if not crop.size:
                    continue
                frame = int(indices[len(indices) // 2])
                regions = face_regions(crop, detector, predictor)
                checks, enrichment, error, grids, baseline = explain_frame(scorer, crop, heads[method], regions, rng)
                samples.append({
                    "method": method, "group": group, "video": entry["stem"], "label": entry["label"],
                    "frame": frame, "baseline_hotspot_drop": checks["sbi"]["hotspot"],
                    "baseline_random_drop": checks["sbi"]["random"], "baseline_win": checks["sbi"]["win"],
                    "same_head_hotspot_drop": checks["same_head_gradcam"]["hotspot"],
                    "same_head_random_drop": checks["same_head_gradcam"]["random"],
                    "same_head_win": checks["same_head_gradcam"]["win"],
                    "candidate_hotspot_drop": checks[MAIN_MODEL]["hotspot"],
                    "candidate_random_drop": checks[MAIN_MODEL]["random"], "candidate_win": checks[MAIN_MODEL]["win"],
                    "boundary": enrichment.get("boundary"), "interior": enrichment.get("interior"),
                    "outside": enrichment.get("outside"), "reconstruction_error": error,
                })
                selected_rows[method].append({"group": group, "video": entry["stem"], "frame": frame, "label": entry["label"]})
                if entry["label"] and method not in examples:
                    example = directory / "examples" / f"{method}.png"
                    save_example(example, crop, baseline, grids["stable"])
                    examples[method] = {"file": str(example), "video": entry["stem"], "frame": frame}
        print(f"Explained {method}", flush=True)

    fake_samples = [sample for sample in samples if sample["label"] == 1]
    summary = {}
    for label, subset in [("all", fake_samples)] + [(method, [s for s in fake_samples if s["method"] == method]) for method in METHODS]:
        summary[label] = {
            "fake_frames": len(subset),
            "landmark_frames": sum(s["boundary"] is not None for s in subset),
            **{key: float(np.mean([s[key] for s in subset if s[key] is not None]))
               for key in ("baseline_win", "candidate_win", "baseline_hotspot_drop", "baseline_random_drop",
                           "same_head_win", "same_head_hotspot_drop", "same_head_random_drop",
                           "candidate_hotspot_drop", "candidate_random_drop", "boundary", "interior", "outside")
               if any(s[key] is not None for s in subset)},
        }
    write_rows(directory / "explanation-frames.csv", samples)
    error = max(s["reconstruction_error"] for s in samples)
    write_json(directory / "explanations.json", {
        "hotspot_fraction": 0.15, "random_translations": 5, "frames": len(samples),
        "stats": summary, "max_logit_reconstruction_error": error,
        "examples": examples, "selection": selected_rows,
    })
    print(json.dumps(summary["all"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "shared-features")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--landmarks", type=Path, default=WEIGHTS / "shape_predictor_81_face_landmarks.dat")
    parser.add_argument("--per-method", type=int, default=8)
    args = parser.parse_args()
    if args.per_method < 1:
        parser.error("--per-method must be positive")
    run(args.out, args.per_method, args.device, args.landmarks)


if __name__ == "__main__":
    main()
