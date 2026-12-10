"""Re-encode a fixed validation subset and measure end-to-end compression robustness."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .data import METHODS
from .feature_study import feature_path, pooled_features, sample_crops
from .runtime import RUNS, atomic_write, configure_runtime, write_json
from .shared_features import MAIN_MODEL, MEDIAN_MODELS, get_metrics, temporal_heads, video_score, write_rows


def subset(manifest, count):
    rows = [row for row in manifest["rows"] if row["split"] == "val"]
    groups = sorted({row["group"] for row in rows})
    rng = np.random.default_rng(manifest["config"]["seed"] + 2)
    selected = rng.choice(groups, min(count, len(groups)), replace=False)
    return [row for row in rows if row["group"] in selected]


def encode(source, destination, ffmpeg):
    if destination.is_file():
        return

    def write(path):
        subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", source, "-map", "0:v:0",
             "-an", "-c:v", "libx264", "-preset", "fast", "-threads", "2",
             "-pix_fmt", "yuv420p", "-crf", "38", "-f", "mp4", str(path)],
            check=True,
        )
    atomic_write(destination, write)


def encode_all(directory, rows):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("FFmpeg with libx264 is required for the video stress test")
    paths = [directory / "h264-crf38" / row["method"] / f"{row['stem']}.mp4" for row in rows]
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda row, path: encode(row["path"], path, ffmpeg), rows, paths))
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    return paths, version


def score(directory, paths, rows, cfg, version, device, retina_device):
    configure_runtime()
    import cv2
    import torch
    from tqdm import tqdm

    from .inference import Scorer

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    scorer = Scorer(Path(cfg["checkpoint"]), device, retina_device=retina_device, retina_size=cfg["retina_size"])
    if str(scorer.device) != cfg["device"] or scorer.retina_device != cfg["retina_device"]:
        raise ValueError("Video stress scoring requires the feature study's device settings")
    heads = json.loads((directory / "heads.json").read_text())
    heads = {fold: {name: {"weight": np.asarray(head["weight"]), "bias": head["bias"]}
                    for name, head in models.items()} for fold, models in heads.items()}
    for models in heads.values():
        models.update(temporal_heads(models))
    evaluated = ("sbi", MAIN_MODEL, *MEDIAN_MODELS)
    predictions, coverage = [], {}
    for source, row in tqdm(list(zip(paths, rows)), desc="Re-encoded video scoring", unit="video"):
        with np.load(feature_path(directory, row), allow_pickle=False) as original:
            clean = original["features"][0]
            clean_sampled = int(original["sampled"])
        cache = directory / "h264-features" / row["method"] / f"{row['stem']}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as compressed:
                features = compressed["features"]
                sampled = int(compressed["sampled"])
        else:
            crops, _, sampled = sample_crops(scorer, source, cfg["frames"])
            features = pooled_features(scorer, crops) if crops else np.empty((0, clean.shape[1]))

            def write_archive(path):
                with path.open("wb") as handle:
                    np.savez_compressed(handle, features=features, sampled=sampled)

            atomic_write(cache, write_archive)
        for view, values, count in (("c23", clean, clean_sampled), ("h264-crf38", features, sampled)):
            totals = coverage.setdefault(view, {"valid": 0, "sampled": 0, "no_face": 0})
            totals["valid"] += len(values)
            totals["sampled"] += count
            totals["no_face"] += not len(values)
            folds = (row["method"],) if row["label"] else METHODS
            for fold in folds:
                predictions.append({
                    "method_fold": fold, "group": row["group"], "video": row["stem"],
                    "view": view, "label": row["label"], "sampled": count, "valid": len(values),
                    **{model: video_score(values, heads[fold][model]) for model in evaluated},
                })
    results = {}
    for view in coverage:
        results[view] = {}
        for model in evaluated:
            measures = [get_metrics([r for r in predictions if r["view"] == view and r["method_fold"] == fold], model)
                        for fold in METHODS]
            results[view][model] = {key: float(np.mean([metric[key] for metric in measures])) for key in ("auc", "ap")}
    write_rows(directory / "video-stress-predictions.csv", predictions)
    write_json(directory / "video-stress.json", {
        "videos": len(rows), "groups": sorted({row["group"] for row in rows}),
        "frames_per_video": cfg["frames"], "ffmpeg": version,
        "device": str(scorer.device), "retina_device": scorer.retina_device,
        "coverage": coverage, "macro": results,
    })
    print(json.dumps(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUNS / "shared-features")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    parser.add_argument("--retina-device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    manifest = json.loads((args.out / "manifest.json").read_text())
    rows = subset(manifest, args.pairs)
    paths, version = encode_all(args.out, rows)
    if not args.encode_only:
        score(args.out, paths, rows, manifest["config"], version, args.device, args.retina_device)
    print(f"Prepared {len(rows)} re-encoded videos")


if __name__ == "__main__":
    main()
