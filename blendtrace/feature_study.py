"""Extract paired FF++ c23 features for the generalization study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import check_records, ff_split
from .runtime import DATA, RUNS, WEIGHTS, atomic_write, configure_runtime, write_json


TRAIN_VIEWS = ("c23", "jpeg50")
VAL_VIEWS = ("c23", "jpeg25", "blur", "half")


def rows_for_pairs(root, split, pairs, count):
    group = {subject: "-".join(sorted(pair)) for pair in pairs for subject in pair}
    records = ff_split(root, phase=split, compression="c23")
    records = [record for record in records if record.path.stem.split("_")[0] in group]
    for record in check_records(records, expected=(count * 2, count * 8)):
        subject = record.path.stem.split("_")[0]
        if record.label and record.path.stem.split("_")[1] not in group[subject].split("-"):
            raise ValueError(f"Manipulation crosses the selected pair: {record.path}")
        yield {
            "split": split, "group": group[subject], "subject": subject,
            "label": record.label, "method": record.method,
            "path": str(record.path.resolve()), "stem": record.path.stem,
            "views": list(TRAIN_VIEWS if split == "train" else VAL_VIEWS),
        }


def study_manifest(root, train_pairs, val_pairs, seed):
    rng = np.random.default_rng(seed)
    subjects = set()
    rows = []
    for split, count in (("train", train_pairs), ("val", val_pairs)):
        pairs = json.loads((root / "FaceForensics++" / f"{split}.json").read_text())
        if not 1 <= count <= len(pairs):
            raise ValueError(f"{split} pair count must be between 1 and {len(pairs)}")
        selected = [pairs[i] for i in sorted(rng.choice(len(pairs), count, replace=False))]
        current = {subject for pair in selected for subject in pair}
        if subjects.intersection(current):
            raise ValueError("Train and validation selections overlap")
        subjects.update(current)
        rows.extend(rows_for_pairs(root, split, selected, count))
    return rows


def confirmation_manifest(root, reference, count, seed):
    prior = json.loads(reference.read_text())
    held = {row["subject"] for row in prior["rows"]}
    pairs = json.loads((root / "FaceForensics++" / "val.json").read_text())
    remaining = [pair for pair in pairs if not held.intersection(pair)]
    if not 1 <= count <= len(remaining):
        raise ValueError(f"Confirmation pair count must be between 1 and {len(remaining)}")
    rng = np.random.default_rng(seed + 3)
    selected = [remaining[i] for i in sorted(rng.choice(len(remaining), count, replace=False))]
    return list(rows_for_pairs(root, "val", selected, count))


def transform_crop(crop, view):
    import cv2

    if view == "c23":
        return crop
    if view == "blur":
        return cv2.GaussianBlur(crop, (0, 0), 1.8)
    if view == "half":
        small = cv2.resize(crop, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)
    success, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, int(view[4:])])
    if not success:
        raise ValueError("JPEG re-encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def pooled_features(scorer, images, batch_size=8):
    import torch

    features = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            batch = np.stack(images[start:start + batch_size]).transpose(0, 3, 1, 2)
            rgb = np.ascontiguousarray(batch[:, ::-1])
            tensor = torch.from_numpy(rgb).to(scorer.device, dtype=torch.float32).div_(255)
            spatial = scorer.model.net.extract_features(tensor)
            features.append(spatial.mean(dim=(2, 3)).cpu().numpy())
    return np.concatenate(features)


def largest_face_crop(scorer, frame):
    import cv2

    from .inference import face_crops

    faces = list(face_crops(frame, scorer.face_detector, scorer.image_size))
    if not faces:
        return None
    # Both heads receive the same largest face. This isolates classifier changes.
    crop, _ = max(faces, key=lambda item: np.prod(np.diff(item[1], axis=0)))
    return cv2.cvtColor(crop.transpose(1, 2, 0), cv2.COLOR_RGB2BGR)


def sample_crops(scorer, source, count):
    from .inference import sampled_frames

    crops, indices = [], []
    sampled = 0
    for index, _, frame in sampled_frames(source, count):
        sampled += 1
        crop = largest_face_crop(scorer, frame)
        if crop is not None:
            crops.append(crop)
            indices.append(index)
    return crops, indices, sampled


def feature_path(directory, row):
    return directory / "features" / row["split"] / row["method"] / f"{row['stem']}.npz"


def extract(args):
    configure_runtime()
    import cv2
    import torch
    from tqdm import tqdm

    from .inference import Scorer

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    rows = (confirmation_manifest(args.data_dir, args.confirm_from, args.val_pairs, args.seed)
            if args.confirm_from else study_manifest(args.data_dir, args.train_pairs, args.val_pairs, args.seed))
    scorer = Scorer(args.weights, args.device, retina_device=args.retina_device, retina_size=args.retina_size)
    if not scorer.model.architecture.startswith("efficientnet-"):
        raise ValueError("This study requires an EfficientNet SBI checkpoint")
    head = scorer.model.feature_layer()
    weights = head.weight.detach().cpu().numpy()
    bias = head.bias.detach().cpu().numpy()
    with args.weights.open("rb") as handle:
        checkpoint_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    signature = hashlib.sha256()
    for row in rows:
        source = Path(row["path"]).stat()
        signature.update(json.dumps([row["path"], source.st_size, source.st_mtime_ns]).encode())
    config = {
        "checkpoint": str(args.weights.resolve()), "checkpoint_sha256": checkpoint_hash,
        "data_sha256": signature.hexdigest(),
        "frames": args.frames, "seed": args.seed, "train_pairs": 0 if args.confirm_from else args.train_pairs,
        "val_pairs": args.val_pairs, "device": str(scorer.device), "retina_device": scorer.retina_device,
        "image_size": scorer.image_size, "retina_size": args.retina_size,
        "torch": str(torch.__version__), "opencv": cv2.__version__,
        "train_views": TRAIN_VIEWS, "validation_views": VAL_VIEWS,
        "protocol": "largest-face-crop-perturbations-v1",
    }
    if args.confirm_from:
        config["confirm_from"] = str(args.confirm_from.resolve())
    manifest = args.out / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text())["config"] != json.loads(json.dumps(config)):
        raise ValueError("Study settings changed. Use a separate output directory.")
    write_json(manifest, {
        "config": config, "baseline_weight": (weights[1] - weights[0]).tolist(),
        "baseline_bias": float(bias[1] - bias[0]), "rows": rows,
    })
    for row in tqdm(rows, desc="FF++ feature extraction", unit="video", mininterval=5):
        destination = feature_path(args.out, row)
        if destination.is_file():
            continue
        crops, indices, sampled = sample_crops(scorer, Path(row["path"]), args.frames)
        if crops:
            views = [transform_crop(crop, view) for view in row["views"] for crop in crops]
            features = pooled_features(scorer, views).reshape(len(row["views"]), len(crops), -1)
        else:
            features = np.empty((len(row["views"]), 0, head.in_features), dtype=np.float32)

        def write_archive(path):
            with path.open("wb") as handle:
                np.savez_compressed(
                    handle, features=features, sampled=sampled, indices=indices,
                    crop=crops[len(crops) // 2] if crops and row["split"] == "val" else np.empty(0, dtype=np.uint8),
                )

        atomic_write(destination, write_archive)
    print(f"Extracted {len(rows)} videos into {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS / "FFc23.tar")
    parser.add_argument("--out", type=Path, default=RUNS / "shared-features")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--retina-device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--retina-size", type=int, default=640)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--train-pairs", type=int, default=24)
    parser.add_argument("--val-pairs", type=int, default=20)
    parser.add_argument("--confirm-from", type=Path, help="extract unused validation pairs disjoint from this study manifest")
    args = parser.parse_args()
    if args.frames < 1 or args.retina_size < 32 or args.retina_size % 32:
        parser.error("--frames must be positive and --retina-size must be a positive multiple of 32")
    extract(args)


if __name__ == "__main__":
    main()
