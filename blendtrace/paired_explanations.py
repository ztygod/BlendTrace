"""Check whether replacing highlighted regions with matched genuine pixels changes the score."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .data import METHODS
from .explain_study import contribution_grid, feature_grid, positive_hotspot
from .feature_study import feature_path, largest_face_crop, pooled_features
from .runtime import RUNS, WEIGHTS, configure_runtime, write_json
from .shared_features import MAIN_MODEL, write_rows


def landmarks_for(crop, detector, predictor):
    import cv2

    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    faces = detector(grey, 0)
    if not faces:
        return None
    points = predictor(grey, max(faces, key=lambda box: box.area())).parts()
    return np.asarray([(points[i].x, points[i].y) for i in range(27, 48)], dtype=np.float32)


def align_original(original, fake, detector, predictor):
    import cv2

    original_points = landmarks_for(original, detector, predictor)
    fake_points = landmarks_for(fake, detector, predictor)
    if original_points is None or fake_points is None:
        return None
    transform, _ = cv2.estimateAffinePartial2D(original_points, fake_points, method=cv2.LMEDS)
    if transform is None:
        return None
    return cv2.warpAffine(original, transform, fake.shape[1::-1], borderMode=cv2.BORDER_REFLECT_101)


def restored_patches(crop, original, mask, rng, random_count):
    import cv2

    shifts = [(0, 0)] + [tuple(int(rng.integers(1, size)) for size in mask.shape) for _ in range(random_count)]
    patches = []
    for shift in shifts:
        shifted = np.roll(mask, shift, axis=(0, 1)).astype(np.float32)
        alpha = cv2.GaussianBlur(shifted, (0, 0), 1.5)[:, :, None]
        patches.append(np.rint(crop * (1 - alpha) + original * alpha).astype(np.uint8))
    return patches


def run(directory, device, landmark_weights):
    configure_runtime()
    import cv2
    import dlib
    import torch

    from .inference import Scorer
    from .qualitative import _frame

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    manifest = json.loads((directory / "manifest.json").read_text())
    diagnostics = json.loads((directory / "explanations.json").read_text())
    heads = json.loads((directory / "heads.json").read_text())
    cfg = manifest["config"]
    scorer = Scorer(Path(cfg["checkpoint"]), device, retina_device=cfg["retina_device"], retina_size=cfg["retina_size"])
    detector = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(str(landmark_weights))
    rng = np.random.default_rng(cfg["seed"] + 4)
    lookup = {(row["method"], row["stem"]): row for row in manifest["rows"] if row["split"] == "val"}

    results = []
    skipped = 0
    for method in METHODS:
        head = heads[method][MAIN_MODEL]
        weight = np.asarray(head["weight"])
        for frame in diagnostics["selection"][method]:
            if not frame["label"]:
                continue
            fake_row = lookup[method, frame["video"]]
            genuine_row = lookup["real", fake_row["subject"]]
            with np.load(feature_path(directory, fake_row), allow_pickle=False) as stored:
                fake = stored["crop"]
            with np.load(feature_path(directory, genuine_row), allow_pickle=False) as stored:
                genuine, indices = stored["crop"], stored["indices"]
            if not len(indices) or int(indices[len(indices) // 2]) != frame["frame"]:
                try:
                    genuine = largest_face_crop(scorer, _frame(genuine_row["path"], frame["frame"]))
                except ValueError:
                    genuine = None
            if genuine is None:
                skipped += 1
                continue
            original = align_original(genuine, fake, detector, predictor)
            if original is None:
                skipped += 1
                continue

            spatial = feature_grid(scorer, fake)
            grid = contribution_grid(weight, spatial)
            mask = positive_hotspot(grid, fake.shape[:2], diagnostics["hotspot_fraction"])
            crops = [fake] + restored_patches(fake, original, mask, rng, diagnostics["random_translations"])
            probs = expit(pooled_features(scorer, crops) @ weight + head["bias"])
            drops = probs[0] - probs[1:]
            results.append({
                "method": method, "group": frame["group"], "video": frame["video"], "frame": frame["frame"],
                "hotspot_drop": float(drops[0]), "random_drop": float(drops[1:].mean()),
                "win": bool(drops[0] > drops[1:].mean()),
            })
    if not results:
        raise ValueError("No geometrically aligned real/fake frames for the explanation check")

    def aggregate(rows):
        return {"frames": len(rows), **{
            key: float(np.mean([row[key] for row in rows])) for key in ("hotspot_drop", "random_drop", "win")
        }}

    report = {
        "skipped": skipped, "all": aggregate(results),
        "by_method": {method: aggregate([row for row in results if row["method"] == method])
                      for method in METHODS if any(row["method"] == method for row in results)},
    }
    write_rows(directory / "paired-explanation-frames.csv", results)
    write_json(directory / "paired-explanations.json", report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "shared-features")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--landmarks", type=Path, default=WEIGHTS / "shape_predictor_81_face_landmarks.dat")
    args = parser.parse_args()
    run(args.out, args.device, args.landmarks)


if __name__ == "__main__":
    main()
